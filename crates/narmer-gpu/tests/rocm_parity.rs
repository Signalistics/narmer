#![cfg(feature = "rocm")]

use narmer_core::{NarmerConfig, RopeLayout, RopeTable};
use narmer_gpu::hip::{
    NmPairResult, HipBuf, launch_inv_rope_bridge, launch_materialize_frame, launch_merge_to_budget,
};

#[test]
fn rocm_inv_rope_merge_and_materialize_parity() {
    let cfg = NarmerConfig {
        head_dim: 256,
        rotary_dim: 64,
        rope_layout: RopeLayout::RotateHalf,
        rope_theta: 10_000_000.0,
        gist_cap: 32,
        ..NarmerConfig::default()
    };
    let rope = RopeTable::new(
        cfg.head_dim,
        cfg.rotary_dim,
        cfg.rope_layout,
        cfg.rope_theta,
        cfg.rope_scale,
        None,
    );

    // 1. Test nm_inv_rope_bridge GPU vs CPU RopeTable::inverse_rotate
    let batch = 48usize;
    let mut k_orig = vec![0.0_f32; batch * cfg.head_dim];
    let mut k_post = vec![0.0_f32; batch * cfg.head_dim];
    let mut stored_pos = vec![0.0_f32; batch];

    for b in 0..batch {
        stored_pos[b] = 1000.0 + (b as f32) * 37.5;
        let off = b * cfg.head_dim;
        for d in 0..cfg.head_dim {
            k_orig[off + d] = ((b % 7) as f32 * 0.4 + d as f32 * 0.013).sin();
        }
        rope.rotate(
            &k_orig[off..off + cfg.head_dim],
            &mut k_post[off..off + cfg.head_dim],
            stored_pos[b],
        );
    }

    let d_k_post = HipBuf::from_slice(&k_post).expect("hipMalloc k_post");
    let d_pos = HipBuf::from_slice(&stored_pos).expect("hipMalloc pos");
    let d_inv_freq = HipBuf::from_slice(rope.inv_freq()).expect("hipMalloc inv_freq");
    let mut d_k_pre = HipBuf::<f32>::alloc(batch * cfg.head_dim).expect("hipMalloc k_pre");
    let mut d_k_norm = HipBuf::<f32>::alloc(batch).expect("hipMalloc k_norm");

    launch_inv_rope_bridge(
        &d_k_post,
        &d_pos,
        &d_inv_freq,
        &mut d_k_pre,
        &mut d_k_norm,
        batch,
        &cfg,
    )
    .expect("inv_rope_bridge launch");

    let mut h_k_pre = vec![0.0_f32; batch * cfg.head_dim];
    let mut h_k_norm = vec![0.0_f32; batch];
    d_k_pre.download(&mut h_k_pre).unwrap();
    d_k_norm.download(&mut h_k_norm).unwrap();

    let mut max_inv_err = 0.0_f32;
    for i in 0..k_orig.len() {
        max_inv_err = max_inv_err.max((h_k_pre[i] - k_orig[i]).abs());
    }
    assert!(
        max_inv_err < 1e-4,
        "GPU inv_rope_bridge parity error too large: {max_inv_err}"
    );

    // 2. Test asynchronous GPU merge_to_budget (48 -> 32 wells with zero host sync between steps)
    let mut v_init = vec![0.25_f32; batch * cfg.head_dim];
    for b in 0..batch {
        for d in 0..cfg.head_dim {
            v_init[b * cfg.head_dim + d] = ((b as f32) * 0.1 + d as f32 * 0.02).cos();
        }
    }
    let mut d_v = HipBuf::from_slice(&v_init).unwrap();
    let mut d_mass = HipBuf::from_slice(&vec![1.0_f32; batch]).unwrap();
    let mut d_tpos = HipBuf::from_slice(&(0..batch).map(|i| i as f64).collect::<Vec<_>>()).unwrap();
    let mut d_read = HipBuf::from_slice(&vec![0.0_f32; batch]).unwrap();
    let mut d_topics = HipBuf::from_slice(&(0..batch).map(|i| (i % 4) as u16).collect::<Vec<_>>()).unwrap();
    let mut d_row_best = HipBuf::<NmPairResult>::alloc(batch).unwrap();
    let mut d_global_best = HipBuf::<NmPairResult>::alloc(1).unwrap();

    launch_merge_to_budget(
        &mut d_k_pre,
        &mut d_v,
        &mut d_k_norm,
        &mut d_mass,
        &mut d_tpos,
        &mut d_read,
        &mut d_topics,
        &mut d_row_best,
        &mut d_global_best,
        batch,
        cfg.gist_cap,
        &cfg,
        Some(0),
    )
    .expect("merge_to_budget launch");

    let mut h_mass = vec![0.0_f32; cfg.gist_cap];
    d_mass.download(&mut h_mass).unwrap();
    let total_mass: f32 = h_mass.iter().sum();
    assert!(
        (total_mass - batch as f32).abs() < 1e-3,
        "mass conservation violated on GPU: got {total_mass}, expected {batch}"
    );

    // 3. Test nm_materialize_frame_rope GPU vs CPU RopeTable::rotate + log-mass bias
    let mut h_k_merged = vec![0.0_f32; cfg.gist_cap * cfg.head_dim];
    d_k_pre.download(&mut h_k_merged).unwrap();
    let delta_pos: Vec<f32> = (0..cfg.gist_cap).map(|i| 64.0 + i as f32 * 1.5).collect();
    let d_delta = HipBuf::from_slice(&delta_pos).unwrap();
    let mut d_k_frame = HipBuf::<f32>::alloc(cfg.gist_cap * cfg.head_dim).unwrap();
    let mut d_v_frame = HipBuf::<f32>::alloc(cfg.gist_cap * cfg.head_dim).unwrap();
    let mut d_bias = HipBuf::<f32>::alloc(cfg.gist_cap).unwrap();

    launch_materialize_frame(
        &d_k_pre,
        &d_v,
        &d_delta,
        &d_mass,
        &d_inv_freq,
        &mut d_k_frame,
        &mut d_v_frame,
        &mut d_bias,
        cfg.gist_cap,
        &cfg,
    )
    .expect("materialize_frame launch");

    let mut h_k_frame = vec![0.0_f32; cfg.gist_cap * cfg.head_dim];
    let mut h_bias = vec![0.0_f32; cfg.gist_cap];
    d_k_frame.download(&mut h_k_frame).unwrap();
    d_bias.download(&mut h_bias).unwrap();

    let mut max_mat_err = 0.0_f32;
    let mut cpu_rot = vec![0.0_f32; cfg.head_dim];
    for s in 0..cfg.gist_cap {
        let off = s * cfg.head_dim;
        rope.rotate(
            &h_k_merged[off..off + cfg.head_dim],
            &mut cpu_rot,
            delta_pos[s],
        );
        for d in 0..cfg.head_dim {
            max_mat_err = max_mat_err.max((h_k_frame[off + d] - cpu_rot[d]).abs());
        }
        let expected_bias = if h_mass[s] > 1.0 {
            cfg.mass_bias_alpha * h_mass[s].ln()
        } else {
            0.0
        };
        assert!(
            (h_bias[s] - expected_bias).abs() < 1e-4,
            "attn_bias mismatch at slot {s}: {} vs {expected_bias}",
            h_bias[s]
        );
    }
    assert!(
        max_mat_err < 1e-4,
        "GPU materialize_frame parity error too large: {max_mat_err}"
    );
    eprintln!(
        "ROCm R9700 parity PASS: inv_rope max_err={max_inv_err:.2e}, materialize max_err={max_mat_err:.2e}, total_mass={total_mass:.1}"
    );
}
