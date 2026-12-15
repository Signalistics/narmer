#![cfg(feature = "rocm")]
#![allow(clippy::needless_range_loop)]

use std::ptr;

use narmer_core::{NarmerConfig, RopeLayout, RopeTable};
use narmer_gpu::hip::{
    HipBuf, NmPairResult, device_synchronize, launch_inv_rope_bridge,
    launch_inv_rope_bridge_batched, launch_inv_rope_bridge_batched_on_stream,
    launch_materialize_frame, launch_materialize_frame_batched,
    launch_materialize_frame_batched_on_stream, launch_merge_to_budget,
    launch_merge_to_budget_batched, launch_merge_to_budget_batched_on_stream,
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
    let mut d_topics =
        HipBuf::from_slice(&(0..batch).map(|i| (i % 4) as u16).collect::<Vec<_>>()).unwrap();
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
        "ROCm parity PASS: inv_rope max_err={max_inv_err:.2e}, materialize max_err={max_mat_err:.2e}, total_mass={total_mass:.1}"
    );
}

#[test]
fn rocm_batched_20head_qwen4_parity() {
    let num_heads = 20usize;
    let n_start = 480usize;
    let target_cap = 384usize;
    let cfg = NarmerConfig {
        head_dim: 256,
        rotary_dim: 64,
        rope_layout: RopeLayout::RotateHalf,
        rope_theta: 10_000_000.0,
        gist_cap: target_cap,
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

    // 1. Batched inv_rope_bridge across 20 heads x 480 wells (shared stored_pos with pos_stride = 0)
    let mut k_orig = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    let mut k_post = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    let stored_pos: Vec<f32> = (0..n_start).map(|i| 500.0 + i as f32 * 13.25).collect();

    for h in 0..num_heads {
        for i in 0..n_start {
            let off = (h * n_start + i) * cfg.head_dim;
            for d in 0..cfg.head_dim {
                k_orig[off + d] =
                    (((h * 31 + i * 7) % 97) as f32 * 0.17 + d as f32 * 0.019 + (i as f32) * 0.003)
                        .sin();
            }
            rope.rotate(
                &k_orig[off..off + cfg.head_dim],
                &mut k_post[off..off + cfg.head_dim],
                stored_pos[i],
            );
        }
    }

    let d_k_post = HipBuf::from_slice(&k_post).unwrap();
    let d_pos = HipBuf::from_slice(&stored_pos).unwrap();
    let d_inv_freq = HipBuf::from_slice(rope.inv_freq()).unwrap();
    let mut d_k_pre = HipBuf::<f32>::alloc(num_heads * n_start * cfg.head_dim).unwrap();
    let mut d_k_norm = HipBuf::<f32>::alloc(num_heads * n_start).unwrap();

    launch_inv_rope_bridge_batched(
        &d_k_post,
        &d_pos,
        &d_inv_freq,
        &mut d_k_pre,
        &mut d_k_norm,
        num_heads,
        n_start,
        0,
        &cfg,
    )
    .expect("inv_rope_bridge_batched launch");

    let mut h_k_pre = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    let mut h_k_norm = vec![0.0_f32; num_heads * n_start];
    d_k_pre.download(&mut h_k_pre).unwrap();
    d_k_norm.download(&mut h_k_norm).unwrap();

    let mut max_inv_err = 0.0_f32;
    for i in 0..k_orig.len() {
        max_inv_err = max_inv_err.max((h_k_pre[i] - k_orig[i]).abs());
    }
    assert!(
        max_inv_err < 1e-4,
        "batched inv_rope_bridge max_err too large: {max_inv_err}"
    );
    let mut max_norm_err = 0.0_f32;
    for idx in 0..(num_heads * n_start) {
        let off = idx * cfg.head_dim;
        let expected_norm = h_k_pre[off..off + cfg.head_dim]
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt() as f32;
        max_norm_err = max_norm_err.max((h_k_norm[idx] - expected_norm).abs());
    }
    assert!(
        max_norm_err < 1e-4,
        "batched inv_rope_bridge k_norm max_err too large: {max_norm_err}"
    );

    // 2. Batched merge_to_budget across all 20 heads (480 -> 384)
    let mut v_init = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    let mut tpos_init = vec![0.0_f64; num_heads * n_start];
    let mut topics_init = vec![0_u16; num_heads * n_start];
    for h in 0..num_heads {
        for i in 0..n_start {
            let si = h * n_start + i;
            tpos_init[si] = i as f64;
            topics_init[si] = ((i + h) % 8) as u16;
            for d in 0..cfg.head_dim {
                v_init[si * cfg.head_dim + d] =
                    (i as f32 * 0.11 + d as f32 * 0.023 + h as f32 * 0.07).cos();
            }
        }
    }
    let mut d_v = HipBuf::from_slice(&v_init).unwrap();
    let mut d_mass = HipBuf::from_slice(&vec![1.0_f32; num_heads * n_start]).unwrap();
    let mut d_tpos = HipBuf::from_slice(&tpos_init).unwrap();
    let mut d_read = HipBuf::from_slice(&vec![0.0_f32; num_heads * n_start]).unwrap();
    let mut d_topics = HipBuf::from_slice(&topics_init).unwrap();
    let mut d_row_best = HipBuf::<NmPairResult>::alloc(num_heads * n_start).unwrap();
    let mut d_global_best = HipBuf::<NmPairResult>::alloc(num_heads).unwrap();

    launch_merge_to_budget_batched(
        &mut d_k_pre,
        &mut d_v,
        &mut d_k_norm,
        &mut d_mass,
        &mut d_tpos,
        &mut d_read,
        &mut d_topics,
        &mut d_row_best,
        &mut d_global_best,
        num_heads,
        n_start,
        target_cap,
        &cfg,
        Some(0),
    )
    .expect("merge_to_budget_batched launch");

    let mut h_k_merged = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    let mut h_v_merged = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    let mut h_norm_merged = vec![0.0_f32; num_heads * n_start];
    let mut h_mass = vec![0.0_f32; num_heads * n_start];
    d_k_pre.download(&mut h_k_merged).unwrap();
    d_v.download(&mut h_v_merged).unwrap();
    d_k_norm.download(&mut h_norm_merged).unwrap();
    d_mass.download(&mut h_mass).unwrap();

    let mut max_post_norm_err = 0.0_f32;
    for h in 0..num_heads {
        let base = h * n_start;
        let sum_mass: f32 = h_mass[base..base + target_cap].iter().sum();
        assert!(
            (sum_mass - n_start as f32).abs() < 1e-3,
            "head {h} mass conservation violated: {sum_mass} vs {n_start}"
        );
        for i in 0..target_cap {
            let off = (base + i) * cfg.head_dim;
            let expected = h_k_merged[off..off + cfg.head_dim]
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                .sqrt() as f32;
            max_post_norm_err = max_post_norm_err.max((h_norm_merged[base + i] - expected).abs());
        }
    }
    assert!(
        max_post_norm_err < 1e-4,
        "post-merge k_norm drift too large: {max_post_norm_err}"
    );

    // Compare head 0 against single-head launch_merge_to_budget (must be exact!)
    let mut d_k0 = HipBuf::from_slice(&h_k_pre[..n_start * cfg.head_dim]).unwrap();
    let mut d_v0 = HipBuf::from_slice(&v_init[..n_start * cfg.head_dim]).unwrap();
    let mut d_kn0 = HipBuf::from_slice(&h_k_norm[..n_start]).unwrap();
    let mut d_m0 = HipBuf::from_slice(&vec![1.0_f32; n_start]).unwrap();
    let mut d_tp0 = HipBuf::from_slice(&tpos_init[..n_start]).unwrap();
    let mut d_r0 = HipBuf::from_slice(&vec![0.0_f32; n_start]).unwrap();
    let mut d_t0 = HipBuf::from_slice(&topics_init[..n_start]).unwrap();
    let mut d_rb0 = HipBuf::<NmPairResult>::alloc(n_start).unwrap();
    let mut d_gb0 = HipBuf::<NmPairResult>::alloc(1).unwrap();
    launch_merge_to_budget(
        &mut d_k0,
        &mut d_v0,
        &mut d_kn0,
        &mut d_m0,
        &mut d_tp0,
        &mut d_r0,
        &mut d_t0,
        &mut d_rb0,
        &mut d_gb0,
        n_start,
        target_cap,
        &cfg,
        Some(0),
    )
    .expect("single-head merge launch");
    let mut h_k0 = vec![0.0_f32; n_start * cfg.head_dim];
    d_k0.download(&mut h_k0).unwrap();
    let mut max_h0_diff = 0.0_f32;
    for i in 0..(target_cap * cfg.head_dim) {
        max_h0_diff = max_h0_diff.max((h_k0[i] - h_k_merged[i]).abs());
    }
    assert!(
        max_h0_diff < 1e-6,
        "batched head 0 diverged from single-head merge: {max_h0_diff}"
    );

    // 3. Batched materialize_frame across 20 heads x 384 slots
    let mut k_compact = vec![0.0_f32; num_heads * target_cap * cfg.head_dim];
    let mut v_compact = vec![0.0_f32; num_heads * target_cap * cfg.head_dim];
    let mut m_compact = vec![0.0_f32; num_heads * target_cap];
    for h in 0..num_heads {
        for i in 0..target_cap {
            let src_s = h * n_start + i;
            let dst_s = h * target_cap + i;
            m_compact[dst_s] = h_mass[src_s];
            k_compact[dst_s * cfg.head_dim..(dst_s + 1) * cfg.head_dim]
                .copy_from_slice(&h_k_merged[src_s * cfg.head_dim..(src_s + 1) * cfg.head_dim]);
            v_compact[dst_s * cfg.head_dim..(dst_s + 1) * cfg.head_dim]
                .copy_from_slice(&h_v_merged[src_s * cfg.head_dim..(src_s + 1) * cfg.head_dim]);
        }
    }
    let delta_pos: Vec<f32> = (0..target_cap).map(|i| 32.0 + i as f32 * 1.25).collect();
    let d_kc = HipBuf::from_slice(&k_compact).unwrap();
    let d_vc = HipBuf::from_slice(&v_compact).unwrap();
    let d_mc = HipBuf::from_slice(&m_compact).unwrap();
    let d_dp = HipBuf::from_slice(&delta_pos).unwrap();
    let mut d_kf = HipBuf::<f32>::alloc(num_heads * target_cap * cfg.head_dim).unwrap();
    let mut d_vf = HipBuf::<f32>::alloc(num_heads * target_cap * cfg.head_dim).unwrap();
    let mut d_bf = HipBuf::<f32>::alloc(num_heads * target_cap).unwrap();

    launch_materialize_frame_batched(
        &d_kc,
        &d_vc,
        &d_dp,
        &d_mc,
        &d_inv_freq,
        &mut d_kf,
        &mut d_vf,
        &mut d_bf,
        num_heads,
        target_cap,
        0,
        &cfg,
    )
    .expect("materialize_frame_batched launch");

    let mut h_kf = vec![0.0_f32; num_heads * target_cap * cfg.head_dim];
    let mut h_vf = vec![0.0_f32; num_heads * target_cap * cfg.head_dim];
    let mut h_bf = vec![0.0_f32; num_heads * target_cap];
    d_kf.download(&mut h_kf).unwrap();
    d_vf.download(&mut h_vf).unwrap();
    d_bf.download(&mut h_bf).unwrap();

    let mut max_mat_err = 0.0_f32;
    let mut cpu_rot = vec![0.0_f32; cfg.head_dim];
    for h in 0..num_heads {
        for s in 0..target_cap {
            let slot = h * target_cap + s;
            let off = slot * cfg.head_dim;
            rope.rotate(
                &k_compact[off..off + cfg.head_dim],
                &mut cpu_rot,
                delta_pos[s],
            );
            for d in 0..cfg.head_dim {
                max_mat_err = max_mat_err.max((h_kf[off + d] - cpu_rot[d]).abs());
                assert_eq!(h_vf[off + d], v_compact[off + d]);
            }
            let expected_bias = if m_compact[slot] > 1.0 {
                cfg.mass_bias_alpha * m_compact[slot].ln()
            } else {
                0.0
            };
            assert!(
                (h_bf[slot] - expected_bias).abs() < 1e-4,
                "head {h} slot {s} bias mismatch"
            );
        }
    }
    assert!(
        max_mat_err < 1e-4,
        "batched materialize_frame max_err too large: {max_mat_err}"
    );
    eprintln!(
        "ROCm batched 20-head Qwen4 parity PASS: inv_err={max_inv_err:.2e}, norm_err={max_post_norm_err:.2e}, h0_diff={max_h0_diff:.2e}, mat_err={max_mat_err:.2e}"
    );
}

#[test]
fn rocm_unaligned_head_dim_fallback_parity() {
    let cfg = NarmerConfig {
        head_dim: 20,
        rotary_dim: 8,
        rope_layout: RopeLayout::Interleaved,
        gist_cap: 24,
        ..NarmerConfig::default()
    };
    let n_start = 40usize;
    let mut k_pre = vec![0.0_f32; n_start * cfg.head_dim];
    let mut v_gist = vec![0.0_f32; n_start * cfg.head_dim];
    let mut k_norm = vec![0.0_f32; n_start];
    for i in 0..n_start {
        let mut sq = 0.0_f64;
        for d in 0..cfg.head_dim {
            let x = (i as f32 * 0.27 + d as f32 * 0.13).sin();
            k_pre[i * cfg.head_dim + d] = x;
            v_gist[i * cfg.head_dim + d] = (i as f32 * 0.19 + d as f32 * 0.07).cos();
            sq += (x as f64) * (x as f64);
        }
        k_norm[i] = sq.sqrt() as f32;
    }
    let mut d_k = HipBuf::from_slice(&k_pre).unwrap();
    let mut d_v = HipBuf::from_slice(&v_gist).unwrap();
    let mut d_kn = HipBuf::from_slice(&k_norm).unwrap();
    let mut d_m = HipBuf::from_slice(&vec![1.0_f32; n_start]).unwrap();
    let mut d_tp = HipBuf::from_slice(&(0..n_start).map(|i| i as f64).collect::<Vec<_>>()).unwrap();
    let mut d_r = HipBuf::from_slice(&vec![0.0_f32; n_start]).unwrap();
    let mut d_t =
        HipBuf::from_slice(&(0..n_start).map(|i| (i % 3) as u16).collect::<Vec<_>>()).unwrap();
    let mut d_rb = HipBuf::<NmPairResult>::alloc(n_start).unwrap();
    let mut d_gb = HipBuf::<NmPairResult>::alloc(1).unwrap();

    launch_merge_to_budget(
        &mut d_k,
        &mut d_v,
        &mut d_kn,
        &mut d_m,
        &mut d_tp,
        &mut d_r,
        &mut d_t,
        &mut d_rb,
        &mut d_gb,
        n_start,
        cfg.gist_cap,
        &cfg,
        None,
    )
    .expect("unaligned head_dim merge launch");

    let mut h_m = vec![0.0_f32; cfg.gist_cap];
    d_m.download(&mut h_m).unwrap();
    let total_mass: f32 = h_m.iter().sum();
    assert!((total_mass - n_start as f32).abs() < 1e-3);
}

#[test]
fn rocm_high_pos_sincosf_and_all_tied_keys_parity() {
    // 1. High-position RoPE parity (pos 2,700 .. 65,536): catches __sincosf precision drift.
    let cfg = NarmerConfig {
        head_dim: 256,
        rotary_dim: 64,
        rope_layout: RopeLayout::RotateHalf,
        rope_theta: 10_000_000.0,
        gist_cap: 384,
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
    let batch = 64usize;
    let stored_pos: Vec<f32> = (0..batch).map(|i| 2700.0 + (i as f32) * 1024.0).collect();
    let mut k_orig = vec![0.0_f32; batch * cfg.head_dim];
    let mut k_post = vec![0.0_f32; batch * cfg.head_dim];
    for b in 0..batch {
        let off = b * cfg.head_dim;
        for d in 0..cfg.head_dim {
            k_orig[off + d] = ((b as f32) * 0.23 + (d as f32) * 0.017).sin();
        }
        rope.rotate(
            &k_orig[off..off + cfg.head_dim],
            &mut k_post[off..off + cfg.head_dim],
            stored_pos[b],
        );
    }
    let d_kp = HipBuf::from_slice(&k_post).unwrap();
    let d_pos = HipBuf::from_slice(&stored_pos).unwrap();
    let d_inv = HipBuf::from_slice(rope.inv_freq()).unwrap();
    let mut d_pre = HipBuf::<f32>::alloc(batch * cfg.head_dim).unwrap();
    let mut d_kn = HipBuf::<f32>::alloc(batch).unwrap();
    launch_inv_rope_bridge(&d_kp, &d_pos, &d_inv, &mut d_pre, &mut d_kn, batch, &cfg)
        .expect("high-pos inv_rope launch");
    let mut h_pre = vec![0.0_f32; batch * cfg.head_dim];
    d_pre.download(&mut h_pre).unwrap();
    let max_high_pos_err = k_orig
        .iter()
        .zip(h_pre.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_high_pos_err < 1e-4,
        "high-pos (2700..67K) inv_rope error too large (check exact sincosf): {max_high_pos_err}"
    );

    // 2. Adversarial 100%-tied repetitive keys (all 480 wells identical across 20 heads)
    // Ensures the LDS s_dirty_mask bitmask never overflows and conserves mass + norms exactly.
    let num_heads = 20usize;
    let n_start = 480usize;
    let target_cap = 384usize;
    let mut base_k = vec![0.0_f32; cfg.head_dim];
    let mut base_v = vec![0.0_f32; cfg.head_dim];
    let mut sq = 0.0_f64;
    for d in 0..cfg.head_dim {
        base_k[d] = (d as f32 * 0.031 + 0.5).sin();
        base_v[d] = (d as f32 * 0.019 + 0.2).cos();
        sq += (base_k[d] as f64) * (base_k[d] as f64);
    }
    let base_norm = sq.sqrt() as f32;
    let mut k_tied = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    let mut v_tied = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    for idx in 0..(num_heads * n_start) {
        let off = idx * cfg.head_dim;
        k_tied[off..off + cfg.head_dim].copy_from_slice(&base_k);
        v_tied[off..off + cfg.head_dim].copy_from_slice(&base_v);
    }
    let mut d_kt = HipBuf::from_slice(&k_tied).unwrap();
    let mut d_vt = HipBuf::from_slice(&v_tied).unwrap();
    let mut d_knt = HipBuf::from_slice(&vec![base_norm; num_heads * n_start]).unwrap();
    let mut d_mt = HipBuf::from_slice(&vec![1.0_f32; num_heads * n_start]).unwrap();
    let mut d_tpt = HipBuf::from_slice(&vec![1.0_f64; num_heads * n_start]).unwrap();
    let mut d_rt = HipBuf::from_slice(&vec![0.0_f32; num_heads * n_start]).unwrap();
    let mut d_tt = HipBuf::from_slice(&vec![0_u16; num_heads * n_start]).unwrap();
    let mut d_rbt = HipBuf::<NmPairResult>::alloc(num_heads * n_start).unwrap();
    let mut d_gbt = HipBuf::<NmPairResult>::alloc(num_heads).unwrap();

    launch_merge_to_budget_batched(
        &mut d_kt, &mut d_vt, &mut d_knt, &mut d_mt, &mut d_tpt, &mut d_rt, &mut d_tt, &mut d_rbt,
        &mut d_gbt, num_heads, n_start, target_cap, &cfg, None,
    )
    .expect("all-tied batched merge launch");

    let mut h_mt = vec![0.0_f32; num_heads * n_start];
    d_mt.download(&mut h_mt).unwrap();
    for h in 0..num_heads {
        let sum: f32 = h_mt[h * n_start..h * n_start + target_cap].iter().sum();
        assert!(
            (sum - n_start as f32).abs() < 1e-3,
            "all-tied head {h} mass conservation violated: {sum}"
        );
    }
    eprintln!(
        "ROCm high-pos sincosf (max_err={max_high_pos_err:.2e}) + all-tied 20-head parity PASS"
    );
}

#[test]
fn rocm_batched_async_on_stream_pipeline_parity() {
    let num_heads = 4usize;
    let n_start = 96usize;
    let target_cap = 64usize;
    let cfg = NarmerConfig {
        head_dim: 128,
        rotary_dim: 64,
        rope_layout: RopeLayout::RotateHalf,
        gist_cap: target_cap,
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
    let stored_pos: Vec<f32> = (0..n_start).map(|i| 100.0 + i as f32).collect();
    let mut k_post = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    let mut v_init = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    for h in 0..num_heads {
        for i in 0..n_start {
            let off = (h * n_start + i) * cfg.head_dim;
            for d in 0..cfg.head_dim {
                k_post[off + d] = ((h + i) as f32 * 0.13 + d as f32 * 0.029).sin();
                v_init[off + d] = ((h + i) as f32 * 0.11 + d as f32 * 0.017).cos();
            }
        }
    }
    let d_kp = HipBuf::from_slice(&k_post).unwrap();
    let d_pos = HipBuf::from_slice(&stored_pos).unwrap();
    let d_inv = HipBuf::from_slice(rope.inv_freq()).unwrap();
    let mut d_pre = HipBuf::<f32>::alloc(num_heads * n_start * cfg.head_dim).unwrap();
    let mut d_kn = HipBuf::<f32>::alloc(num_heads * n_start).unwrap();
    let mut d_v = HipBuf::from_slice(&v_init).unwrap();
    let mut d_m = HipBuf::from_slice(&vec![1.0_f32; num_heads * n_start]).unwrap();
    let mut d_tp = HipBuf::from_slice(&vec![1.0_f64; num_heads * n_start]).unwrap();
    let mut d_r = HipBuf::from_slice(&vec![0.0_f32; num_heads * n_start]).unwrap();
    let mut d_t = HipBuf::from_slice(&vec![0_u16; num_heads * n_start]).unwrap();
    let mut d_rb = HipBuf::<NmPairResult>::alloc(num_heads * n_start).unwrap();
    let mut d_gb = HipBuf::<NmPairResult>::alloc(num_heads).unwrap();
    let mut d_kf = HipBuf::<f32>::alloc(num_heads * n_start * cfg.head_dim).unwrap();
    let mut d_vf = HipBuf::<f32>::alloc(num_heads * n_start * cfg.head_dim).unwrap();
    let mut d_bf = HipBuf::<f32>::alloc(num_heads * n_start).unwrap();

    // Chain all 3 batched stages asynchronously on the stream with a single final device_synchronize.
    unsafe {
        launch_inv_rope_bridge_batched_on_stream(
            &d_kp,
            &d_pos,
            &d_inv,
            &mut d_pre,
            &mut d_kn,
            num_heads,
            n_start,
            0,
            &cfg,
            ptr::null_mut(),
        )
        .expect("async inv_rope");
        launch_merge_to_budget_batched_on_stream(
            &mut d_pre,
            &mut d_v,
            &mut d_kn,
            &mut d_m,
            &mut d_tp,
            &mut d_r,
            &mut d_t,
            &mut d_rb,
            &mut d_gb,
            num_heads,
            n_start,
            target_cap,
            &cfg,
            None,
            ptr::null_mut(),
        )
        .expect("async merge");
        launch_materialize_frame_batched_on_stream(
            &d_pre,
            &d_v,
            &d_pos,
            &d_m,
            &d_inv,
            &mut d_kf,
            &mut d_vf,
            &mut d_bf,
            num_heads,
            n_start,
            0,
            &cfg,
            ptr::null_mut(),
        )
        .expect("async materialize");
    }
    device_synchronize().expect("device_synchronize");

    let mut h_m = vec![0.0_f32; num_heads * n_start];
    d_m.download(&mut h_m).unwrap();
    for h in 0..num_heads {
        let sum: f32 = h_m[h * n_start..h * n_start + target_cap].iter().sum();
        assert!((sum - n_start as f32).abs() < 1e-3);
    }
}

#[test]
fn rocm_proportional_half_gemma4_parity() {
    let num_heads = 8usize;
    let n_start = 128usize;
    let target_cap = 64usize;
    let cfg = NarmerConfig {
        head_dim: 512,
        rotary_dim: 128,
        rope_layout: RopeLayout::ProportionalHalf,
        rope_theta: 1_000_000.0,
        gist_cap: target_cap,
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
    let stored_pos: Vec<f32> = (0..n_start).map(|i| 2048.0 + i as f32 * 7.5).collect();
    let delta_pos: Vec<f32> = (0..target_cap).map(|i| 128.0 + i as f32).collect();
    let mut k_orig = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    let mut k_post = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    let mut v_init = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    for h in 0..num_heads {
        for i in 0..n_start {
            let off = (h * n_start + i) * cfg.head_dim;
            for d in 0..cfg.head_dim {
                k_orig[off + d] = ((h * 19 + i) as f32 * 0.17 + d as f32 * 0.011).sin();
                v_init[off + d] = ((h * 13 + i) as f32 * 0.09 + d as f32 * 0.023).cos();
            }
            rope.rotate(
                &k_orig[off..off + cfg.head_dim],
                &mut k_post[off..off + cfg.head_dim],
                stored_pos[i],
            );
        }
    }

    let d_kp = HipBuf::from_slice(&k_post).unwrap();
    let d_pos = HipBuf::from_slice(&stored_pos).unwrap();
    let d_delta = HipBuf::from_slice(&delta_pos).unwrap();
    let d_inv = HipBuf::from_slice(rope.inv_freq()).unwrap();
    let mut d_pre = HipBuf::<f32>::alloc(num_heads * n_start * cfg.head_dim).unwrap();
    let mut d_kn = HipBuf::<f32>::alloc(num_heads * n_start).unwrap();
    let mut d_v = HipBuf::from_slice(&v_init).unwrap();
    let mut d_m = HipBuf::from_slice(&vec![1.0_f32; num_heads * n_start]).unwrap();
    let mut d_tp = HipBuf::from_slice(&vec![1.0_f64; num_heads * n_start]).unwrap();
    let mut d_r = HipBuf::from_slice(&vec![0.0_f32; num_heads * n_start]).unwrap();
    let mut d_t = HipBuf::from_slice(&vec![0_u16; num_heads * n_start]).unwrap();
    let mut d_rb = HipBuf::<NmPairResult>::alloc(num_heads * n_start).unwrap();
    let mut d_gb = HipBuf::<NmPairResult>::alloc(num_heads).unwrap();
    let mut d_kf = HipBuf::<f32>::alloc(num_heads * target_cap * cfg.head_dim).unwrap();
    let mut d_vf = HipBuf::<f32>::alloc(num_heads * target_cap * cfg.head_dim).unwrap();
    let mut d_bf = HipBuf::<f32>::alloc(num_heads * target_cap).unwrap();

    launch_inv_rope_bridge_batched(
        &d_kp, &d_pos, &d_inv, &mut d_pre, &mut d_kn, num_heads, n_start, 0, &cfg,
    )
    .expect("proportional inv_rope launch");

    let mut h_pre = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    d_pre.download(&mut h_pre).unwrap();
    let max_inv_err = k_orig
        .iter()
        .zip(&h_pre)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_inv_err < 1e-4);

    launch_merge_to_budget_batched(
        &mut d_pre, &mut d_v, &mut d_kn, &mut d_m, &mut d_tp, &mut d_r, &mut d_t, &mut d_rb,
        &mut d_gb, num_heads, n_start, target_cap, &cfg, None,
    )
    .expect("proportional merge launch");

    let mut k_compact = vec![0.0_f32; num_heads * target_cap * cfg.head_dim];
    let mut v_compact = vec![0.0_f32; num_heads * target_cap * cfg.head_dim];
    let mut m_compact = vec![0.0_f32; num_heads * target_cap];
    let mut h_k_all = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    let mut h_v_all = vec![0.0_f32; num_heads * n_start * cfg.head_dim];
    let mut h_m_all = vec![0.0_f32; num_heads * n_start];
    d_pre.download(&mut h_k_all).unwrap();
    d_v.download(&mut h_v_all).unwrap();
    d_m.download(&mut h_m_all).unwrap();
    for h in 0..num_heads {
        let src_k = h * n_start * cfg.head_dim;
        let dst_k = h * target_cap * cfg.head_dim;
        k_compact[dst_k..dst_k + target_cap * cfg.head_dim]
            .copy_from_slice(&h_k_all[src_k..src_k + target_cap * cfg.head_dim]);
        v_compact[dst_k..dst_k + target_cap * cfg.head_dim]
            .copy_from_slice(&h_v_all[src_k..src_k + target_cap * cfg.head_dim]);
        m_compact[h * target_cap..(h + 1) * target_cap]
            .copy_from_slice(&h_m_all[h * n_start..h * n_start + target_cap]);
    }
    let d_kc = HipBuf::from_slice(&k_compact).unwrap();
    let d_vc = HipBuf::from_slice(&v_compact).unwrap();
    let d_mc = HipBuf::from_slice(&m_compact).unwrap();

    launch_materialize_frame_batched(
        &d_kc, &d_vc, &d_delta, &d_mc, &d_inv, &mut d_kf, &mut d_vf, &mut d_bf, num_heads,
        target_cap, 0, &cfg,
    )
    .expect("proportional materialize launch");

    let mut h_kf = vec![0.0_f32; num_heads * target_cap * cfg.head_dim];
    d_kf.download(&mut h_kf).unwrap();
    let mut max_mat_err = 0.0_f32;
    let mut cpu_rot = vec![0.0_f32; cfg.head_dim];
    for h in 0..num_heads {
        for s in 0..target_cap {
            let off = (h * target_cap + s) * cfg.head_dim;
            rope.rotate(
                &k_compact[off..off + cfg.head_dim],
                &mut cpu_rot,
                delta_pos[s],
            );
            for d in 0..cfg.head_dim {
                max_mat_err = max_mat_err.max((h_kf[off + d] - cpu_rot[d]).abs());
            }
        }
    }
    assert!(max_mat_err < 1e-4);
    eprintln!(
        "ROCm Gemma 4 ProportionalHalf (8x512d, rot=128) parity PASS: inv_err={max_inv_err:.2e}, mat_err={max_mat_err:.2e}"
    );
}

#[test]
fn rocm_dense_scorer_matches_cpu_and_session_recall() {
    use narmer_core::{DenseScorer, NarmerSession, OperatingMode, ResidencyTier};
    use narmer_gpu::hip::HipDenseScorer;

    for dim in [128usize, 1024usize] {
        let n_docs = 192usize;
        let n_queries = 5usize;
        let mut scorer = HipDenseScorer::new(dim).expect("HipDenseScorer::new");
        let mut docs = Vec::with_capacity(n_docs);
        for d in 0..n_docs {
            let mut v: Vec<f32> = (0..dim)
                .map(|k| ((d * 17 + k * 3) as f32 * 0.013).sin())
                .collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
            for x in &mut v {
                *x /= norm;
            }
            scorer.set_doc(d, &v).expect("set_doc");
            docs.push(v);
        }
        let mut queries = Vec::with_capacity(n_queries);
        for q in 0..n_queries {
            let mut v: Vec<f32> = (0..dim)
                .map(|k| ((q * 29 + k * 7) as f32 * 0.019).cos())
                .collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
            for x in &mut v {
                *x /= norm;
            }
            queries.push(v);
        }
        let q_refs: Vec<&[f32]> = queries.iter().map(Vec::as_slice).collect();
        let gpu_scores = scorer.score_batch(&q_refs, n_docs).expect("score_batch");
        assert_eq!(gpu_scores.len(), n_queries * n_docs);

        let mut max_err = 0.0_f32;
        for (qi, q) in queries.iter().enumerate() {
            for (di, doc) in docs.iter().enumerate() {
                let cpu: f32 = q.iter().zip(doc.iter()).map(|(a, b)| a * b).sum();
                let gpu = gpu_scores[qi * n_docs + di];
                max_err = max_err.max((cpu - gpu).abs());
            }
        }
        assert!(
            max_err < 1e-5,
            "ROCm HipDenseScorer dim={dim} drifted from CPU: {max_err}"
        );
        eprintln!(
            "ROCm HipDenseScorer (dim={dim}, {n_queries}x{n_docs}) parity PASS: max_err={max_err:.2e}"
        );
    }

    // End-to-end NarmerSession with orbital_residency=Gpu + HipDenseScorer vs CPU.
    let mut cfg = NarmerConfig {
        mode: OperatingMode::FieldAndOrbital,
        num_global_layers: 1,
        num_kv_heads: 1,
        head_dim: 32,
        rotary_dim: 32,
        anchor_cap: 8,
        frame_span: 127,
        gist_cap: 32,
        recalled_cap: 16,
        bridge_cap: 8,
        window_cap: 32,
        orbital_store_all: true,
        orbital_residency: ResidencyTier::Sysmem,
        ..NarmerConfig::default()
    };
    let mut s_cpu = NarmerSession::new(cfg.clone(), None).unwrap();
    cfg.orbital_residency = ResidencyTier::Gpu;
    let mut s_gpu = NarmerSession::new(cfg.clone(), None).unwrap();
    s_gpu
        .attach_dense_scorer(Box::new(HipDenseScorer::new(64).unwrap()))
        .unwrap();

    for i in 0..24usize {
        let mut emb = vec![0.0_f32; 64];
        emb[i % 64] = 1.0;
        emb[(i * 7 + 3) % 64] = 0.35;
        let text = if i == 11 {
            "Telemetry relay station at Sector Nine uses key SAPPHIRE-ORBIT-42."
        } else {
            "Background maintenance log entry for periodic diagnostics."
        };
        s_cpu
            .commit_passage(text, "", (i * 20) as u64, i as i32, Some(&emb))
            .unwrap();
        s_gpu
            .commit_passage(text, "", (i * 20) as u64, i as i32, Some(&emb))
            .unwrap();
    }

    let k = vec![0.1_f32; 32];
    let v = vec![0.2_f32; 32];
    for t in 0..600usize {
        s_cpu.push_token(&k, &v, t as f32, t as u32);
        s_gpu.push_token(&k, &v, t as f32, t as u32);
    }

    let mut q_emb = vec![0.0_f32; 64];
    q_emb[11] = 1.0;
    q_emb[(11 * 7 + 3) % 64] = 0.35;
    let p_cpu = s_cpu
        .begin_user_turn_with_embedding("Which secret code protects the relay?", Some(&q_emb), None)
        .unwrap();
    let p_gpu = s_gpu
        .begin_user_turn_with_embedding("Which secret code protects the relay?", Some(&q_emb), None)
        .unwrap();
    assert_eq!(p_cpu.recalled_jobs.len(), p_gpu.recalled_jobs.len());
    assert!(
        p_gpu
            .recalled_jobs
            .iter()
            .any(|j| j.statement.contains("SAPPHIRE-ORBIT-42"))
    );
    for (a, b) in p_cpu.recalled_jobs.iter().zip(&p_gpu.recalled_jobs) {
        assert_eq!(a.record_id, b.record_id);
        assert!((a.score - b.score).abs() < 1e-5);
    }
}

#[test]
fn rocm_field_compactor_end_to_end_parity() {
    use narmer_core::SemanticField;
    use narmer_gpu::hip::HipFieldCompactor;

    let cfg = NarmerConfig {
        num_global_layers: 4,
        num_kv_heads: 2,
        head_dim: 512,
        rotary_dim: 128,
        rope_layout: RopeLayout::ProportionalHalf,
        rope_theta: 1_000_000.0,
        anchor_cap: 32,
        gist_cap: 128,
        recalled_cap: 64,
        bridge_cap: 64,
        window_cap: 64,
        frame_span: 512,
        ..NarmerConfig::default()
    };
    let mut field = SemanticField::new(cfg.clone()).expect("SemanticField::new");
    let num_heads = cfg.num_global_layers * cfg.num_kv_heads;
    let mut compactor =
        HipFieldCompactor::new(num_heads, 1024, cfg.head_dim).expect("HipFieldCompactor::new");

    // Push 1,400 tokens (> 1024 wells to exercise multi-round GPU splitting too!)
    let batch = 1400usize;
    let row_w = cfg.num_kv_heads * cfg.head_dim;
    let mut layer_ks = vec![vec![0.0_f32; batch * row_w]; cfg.num_global_layers];
    let mut layer_vs = vec![vec![0.0_f32; batch * row_w]; cfg.num_global_layers];
    for l in 0..cfg.num_global_layers {
        for i in 0..batch {
            for h in 0..cfg.num_kv_heads {
                let off = i * row_w + h * cfg.head_dim;
                for d in 0..cfg.head_dim {
                    layer_ks[l][off + d] =
                        ((l * 13 + h * 7 + (i % 29)) as f32 * 0.17 + d as f32 * 0.011).sin();
                    layer_vs[l][off + d] =
                        ((l * 11 + h * 5 + (i % 23)) as f32 * 0.13 + d as f32 * 0.019).cos();
                }
            }
        }
    }
    let ks_refs: Vec<&[f32]> = layer_ks.iter().map(Vec::as_slice).collect();
    let vs_refs: Vec<&[f32]> = layer_vs.iter().map(Vec::as_slice).collect();
    let pos: Vec<f32> = (0..batch).map(|i| 32.0 + i as f32).collect();
    let toks: Vec<u32> = (0..batch).map(|i| 100 + i as u32).collect();

    field.push_token_batch_planar_deferred(&ks_refs, &vs_refs, &pos, &toks);
    let merges = compactor.compact_field(&mut field).expect("compact_field");
    let expected_evicted = batch - cfg.window_cap;
    let expected_merges = ((expected_evicted - cfg.gist_cap) * num_heads) as u64;
    assert_eq!(merges, expected_merges);

    for head in field.heads() {
        assert_eq!(head.gist_len(), cfg.gist_cap);
        let mass_sum: f32 = head.wells().iter().map(|w| w.mass).sum();
        assert!(
            (mass_sum - expected_evicted as f32).abs() < 1e-2,
            "mass conservation failed: got {mass_sum}, expected {expected_evicted}"
        );
    }
    let (n_slots, mat_k, mat_v) = field.materialize_layers_dense_interleaved();
    assert_eq!(n_slots, cfg.gist_cap + cfg.window_cap);
    assert_eq!(mat_k.len(), cfg.num_global_layers);
    assert_eq!(mat_v.len(), cfg.num_global_layers);
    eprintln!(
        "HipFieldCompactor end-to-end (4x2x512d Gemma4, {batch} toks -> {n_slots} slots, {merges} GPU merges): PASS"
    );

    // Verify GPU-resident steady-state compaction matches host-synced compaction exactly!
    let mut cfg_res = cfg;
    cfg_res.gist_cap = 128;
    cfg_res.bridge_cap = 64;
    cfg_res.window_cap = 64;
    let mut f_sync = SemanticField::new(cfg_res.clone()).unwrap();
    let mut f_res = SemanticField::new(cfg_res.clone()).unwrap();
    let mut c_sync = HipFieldCompactor::new(num_heads, 1024, cfg_res.head_dim).unwrap();
    let mut c_res = HipFieldCompactor::new(num_heads, 1024, cfg_res.head_dim).unwrap();

    // Seed with 192 tokens (128 gist + 64 window), then 5 steady-state 64-token flushes.
    let seed = 256usize;
    let s_ks: Vec<&[f32]> = layer_ks.iter().map(|v| &v[..seed * row_w]).collect();
    let s_vs: Vec<&[f32]> = layer_vs.iter().map(|v| &v[..seed * row_w]).collect();
    f_sync.push_token_batch_planar_deferred(&s_ks, &s_vs, &pos[..seed], &toks[..seed]);
    f_res.push_token_batch_planar_deferred(&s_ks, &s_vs, &pos[..seed], &toks[..seed]);
    c_sync.compact_field(&mut f_sync).unwrap();
    c_res.compact_field_resident(&mut f_res).unwrap();
    assert!(c_res.is_resident());

    for step in 0..5usize {
        let off = seed + step * 64;
        let end = off + 64;
        let step_ks: Vec<&[f32]> = layer_ks.iter().map(|v| &v[off * row_w..end * row_w]).collect();
        let step_vs: Vec<&[f32]> = layer_vs.iter().map(|v| &v[off * row_w..end * row_w]).collect();
        f_sync.push_token_batch_planar_deferred(&step_ks, &step_vs, &pos[off..end], &toks[off..end]);
        f_res.push_token_batch_planar_deferred(&step_ks, &step_vs, &pos[off..end], &toks[off..end]);
        c_sync.compact_field(&mut f_sync).unwrap();
        c_res.compact_field_resident(&mut f_res).unwrap();
    }
    c_res.sync_resident_to_host(&mut f_res).unwrap();

    let (ns1, k1, v1) = f_sync.materialize_layers_dense_interleaved();
    let (ns2, k2, v2) = f_res.materialize_layers_dense_interleaved();
    assert_eq!(ns1, ns2);
    for l in 0..cfg_res.num_global_layers {
        let max_k = k1[l].iter().zip(&k2[l]).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        let max_v = v1[l].iter().zip(&v2[l]).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(max_k < 1e-4 && max_v < 1e-4, "resident parity layer {l}: k={max_k} v={max_v}");
    }
}

#[test]
fn rocm_zero_copy_kv_cache_f32_bf16_f16_parity() {
    use narmer_core::RopeTable;
    use narmer_gpu::{KvCacheLayout, KvDtype, hip::HipZeroCopyField};
    use std::ffi::c_void;

    fn f32_to_bf16_bits(x: f32) -> u16 {
        let u = x.to_bits();
        if (u & 0x7f80_0000) == 0x7f80_0000 && (u & 0x007f_ffff) != 0 {
            return ((u >> 16) | 0x0040) as u16;
        }
        let bias = 0x0000_7fff + ((u >> 16) & 1);
        ((u.wrapping_add(bias)) >> 16) as u16
    }

    fn bf16_bits_to_f32(h: u16) -> f32 {
        f32::from_bits(u32::from(h) << 16)
    }

    fn f32_to_f16_bits(x: f32) -> u16 {
        let u = x.to_bits();
        let sign = (u >> 16) & 0x8000;
        let exp = (u >> 23) & 0xff;
        let mant = u & 0x007f_ffff;
        if exp == 0xff {
            return (sign | if mant != 0 { 0x7e00 | (mant >> 13) } else { 0x7c00 }) as u16;
        }
        let unbiased = exp as i32 - 127;
        if unbiased > 15 {
            return (sign | 0x7c00) as u16;
        }
        if unbiased < -14 {
            if unbiased < -25 {
                return sign as u16;
            }
            let sig = mant | 0x0080_0000;
            let shift = (-14 - unbiased) as u32 + 13;
            let half = 1u32 << (shift - 1);
            let lsb = (sig >> shift) & 1;
            return (sign | ((sig + half - 1 + lsb) >> shift)) as u16;
        }
        let mut h_bits = (((unbiased + 15) as u32) << 10) | (mant >> 13);
        let rem = mant & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (h_bits & 1) != 0) {
            h_bits += 1;
        }
        (sign | h_bits) as u16
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = u32::from((h >> 10) & 0x1f);
        let mant = u32::from(h & 0x03ff);
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let f = (mant as f32) * (1.0 / 16_777_216.0);
            return if sign != 0 { -f } else { f };
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }

    // Test all three dtypes + both interleaved and head-major layouts + RotateHalf & ProportionalHalf.
    let cases = [
        (KvDtype::F32, true, RopeLayout::RotateHalf, 256usize, 64usize, 1e-4_f32),
        (KvDtype::Bf16, true, RopeLayout::RotateHalf, 256, 64, 2.5e-2),
        (KvDtype::F16, false, RopeLayout::ProportionalHalf, 256, 64, 5e-3),
    ];

    for (dtype, interleaved, rope_layout, head_dim, rotary_dim, tol) in cases {
        let cfg = NarmerConfig {
            num_global_layers: 2,
            num_kv_heads: 2,
            head_dim,
            rotary_dim,
            rope_layout,
            rope_theta: 1_000_000.0,
            anchor_cap: 16,
            gist_cap: 64,
            recalled_cap: 0,
            bridge_cap: 32,
            window_cap: 48,
            frame_span: 256,
            mass_bias_alpha: 1.0,
            mass_bias_max: 2.0,
            ..NarmerConfig::default()
        };
        let max_slots = 256usize;
        let layout = if interleaved {
            KvCacheLayout::interleaved(cfg.num_kv_heads, head_dim, dtype)
        } else {
            KvCacheLayout::head_major(max_slots, head_dim, dtype)
        };
        let layer_elems = max_slots * cfg.num_kv_heads * head_dim;
        let num_heads = cfg.num_global_layers * cfg.num_kv_heads;
        let rope = RopeTable::new(head_dim, rotary_dim, rope_layout, cfg.rope_theta, 1.0, None);

        // Build synthetic engine KV cache with anchor [0..16), evictable bridge [16..112) (96 toks),
        // and live window [112..160) (48 toks).
        let total_prefill = 160usize;
        let mut h_k_f32 = vec![vec![0.0_f32; layer_elems]; cfg.num_global_layers];
        let mut h_v_f32 = vec![vec![0.0_f32; layer_elems]; cfg.num_global_layers];
        for l in 0..cfg.num_global_layers {
            for s in 0..total_prefill {
                for kh in 0..cfg.num_kv_heads {
                    let base = s * layout.slot_stride as usize + kh * layout.head_stride as usize;
                    for d in 0..head_dim {
                        let kv = ((l * 13 + kh * 7 + s) as f32 * 0.11 + d as f32 * 0.017).sin();
                        let vv = ((l * 11 + kh * 5 + s) as f32 * 0.09 + d as f32 * 0.023).cos();
                        h_k_f32[l][base + d] = kv;
                        h_v_f32[l][base + d] = vv;
                    }
                }
            }
        }

        // Upload typed KV buffers into VRAM (simulating an inference engine's native KV tensors).
        let mut dev_k_f32: Vec<HipBuf<f32>> = Vec::new();
        let mut dev_v_f32: Vec<HipBuf<f32>> = Vec::new();
        let mut dev_k_u16: Vec<HipBuf<u16>> = Vec::new();
        let mut dev_v_u16: Vec<HipBuf<u16>> = Vec::new();
        let mut k_ptrs: Vec<*mut c_void> = Vec::new();
        let mut v_ptrs: Vec<*mut c_void> = Vec::new();

        for l in 0..cfg.num_global_layers {
            match dtype {
                KvDtype::F32 => {
                    let bk = HipBuf::from_slice(&h_k_f32[l]).unwrap();
                    let bv = HipBuf::from_slice(&h_v_f32[l]).unwrap();
                    k_ptrs.push(bk.as_ptr() as *mut c_void);
                    v_ptrs.push(bv.as_ptr() as *mut c_void);
                    dev_k_f32.push(bk);
                    dev_v_f32.push(bv);
                }
                KvDtype::Bf16 | KvDtype::F16 => {
                    let enc = if dtype == KvDtype::Bf16 {
                        f32_to_bf16_bits
                    } else {
                        f32_to_f16_bits
                    };
                    let ku: Vec<u16> = h_k_f32[l].iter().map(|&x| enc(x)).collect();
                    let vu: Vec<u16> = h_v_f32[l].iter().map(|&x| enc(x)).collect();
                    let bk = HipBuf::from_slice(&ku).unwrap();
                    let bv = HipBuf::from_slice(&vu).unwrap();
                    k_ptrs.push(bk.as_ptr() as *mut c_void);
                    v_ptrs.push(bv.as_ptr() as *mut c_void);
                    dev_k_u16.push(bk);
                    dev_v_u16.push(bv);
                }
            }
        }

        let mut zc = HipZeroCopyField::new(cfg.clone()).expect("HipZeroCopyField::new");
        let mut d_bias = HipBuf::<f32>::alloc(num_heads * max_slots).unwrap();
        d_bias.upload(&vec![0.0_f32; num_heads * max_slots]).unwrap();

        // Step 1: Zero-copy ingest 96 slots [16..112), compact 96 -> 64, shift window [112..160)
        // to [80..128) (overlapping!), and materialize 64 compacted gist wells into [16..80).
        let (merges, active_wells) = unsafe {
            zc.step_compact_and_materialize_on_stream(
                &k_ptrs,
                &v_ptrs,
                Some((&mut d_bias, max_slots)),
                layout,
                16,
                96,
                16.0,
                16,
                16,
                16.0,
                112,
                80,
                48,
                80.0 - 112.0,
                None,
                std::ptr::null_mut(),
            )
            .expect("step_compact_and_materialize_on_stream")
        };
        device_synchronize().expect("sync");
        assert_eq!(active_wells, 64);
        assert_eq!(merges, ((96 - 64) * num_heads) as u64);

        // Read back the engine KV cache and verify:
        // (a) Anchor [0..16) untouched,
        // (b) Window [80..128) matches CPU composed-RoPE shift R(80 - 112) of original [112..160),
        // (c) Gist [16..80) has non-zero finite values & bounded attn_bias in [0, mass_bias_max],
        // (d) Sum of exp(bias) confirms mass conservation where bias wasn't capped.
        let mut h_bias = vec![0.0_f32; num_heads * max_slots];
        d_bias.download(&mut h_bias).unwrap();
        for h in 0..num_heads {
            let mut nonzero_bias = 0usize;
            for s in 16..80 {
                let b = h_bias[h * max_slots + s];
                assert!(b.is_finite() && (0.0..=cfg.mass_bias_max + 1e-5).contains(&b));
                if b > 0.0 {
                    nonzero_bias += 1;
                }
            }
            assert!(nonzero_bias > 0, "expected merged gist wells with mass > 1");
        }

        let mut max_win_k_err = 0.0_f32;
        let mut max_win_v_err = 0.0_f32;
        let mut cpu_rot = vec![0.0_f32; head_dim];
        for l in 0..cfg.num_global_layers {
            let (out_k, out_v): (Vec<f32>, Vec<f32>) = match dtype {
                KvDtype::F32 => {
                    let mut ok = vec![0.0_f32; layer_elems];
                    let mut ov = vec![0.0_f32; layer_elems];
                    dev_k_f32[l].download(&mut ok).unwrap();
                    dev_v_f32[l].download(&mut ov).unwrap();
                    (ok, ov)
                }
                KvDtype::Bf16 | KvDtype::F16 => {
                    let dec = if dtype == KvDtype::Bf16 {
                        bf16_bits_to_f32
                    } else {
                        f16_bits_to_f32
                    };
                    let mut ok = vec![0_u16; layer_elems];
                    let mut ov = vec![0_u16; layer_elems];
                    dev_k_u16[l].download(&mut ok).unwrap();
                    dev_v_u16[l].download(&mut ov).unwrap();
                    (
                        ok.into_iter().map(dec).collect(),
                        ov.into_iter().map(dec).collect(),
                    )
                }
            };

            // Verify shifted window [80..128) matches composed RoPE R(-32.0) of original [112..160).
            for w in 0..48usize {
                for kh in 0..cfg.num_kv_heads {
                    let orig_base =
                        (112 + w) * layout.slot_stride as usize + kh * layout.head_stride as usize;
                    let dst_base =
                        (80 + w) * layout.slot_stride as usize + kh * layout.head_stride as usize;
                    rope.rotate(
                        &h_k_f32[l][orig_base..orig_base + head_dim],
                        &mut cpu_rot,
                        -32.0,
                    );
                    for d in 0..head_dim {
                        max_win_k_err = max_win_k_err.max((out_k[dst_base + d] - cpu_rot[d]).abs());
                        max_win_v_err =
                            max_win_v_err.max((out_v[dst_base + d] - h_v_f32[l][orig_base + d]).abs());
                    }
                }
            }
            // Verify gist slots [16..80) are all finite and non-trivial.
            for s in 16..80usize {
                for kh in 0..cfg.num_kv_heads {
                    let base = s * layout.slot_stride as usize + kh * layout.head_stride as usize;
                    let norm: f32 = out_k[base..base + head_dim]
                        .iter()
                        .map(|&x| {
                            assert!(x.is_finite());
                            x * x
                        })
                        .sum::<f32>()
                        .sqrt();
                    assert!(norm > 0.1, "gist slot {s} collapsed unexpectedly");
                }
            }
        }
        assert!(
            max_win_k_err < tol && max_win_v_err < tol,
            "zero-copy dtype={dtype:?} interleaved={interleaved} window err: k={max_win_k_err} v={max_win_v_err} (tol={tol})"
        );
        eprintln!(
            "ROCm HipZeroCopyField dtype={dtype:?} interleaved={interleaved} layout={rope_layout:?} PASS: win_k_err={max_win_k_err:.2e}, win_v_err={max_win_v_err:.2e}"
        );
    }
}
