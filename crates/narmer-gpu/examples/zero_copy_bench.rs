//! Benchmarks the 100% zero-copy GPU-to-GPU compaction cycle (`ingest` -> `compact` ->
//! `shift_window` -> `materialize_gist`) on Qwen-4 global geometry (`10 layers x 2 KV heads x 256d`,
//! `gist_cap = 384`, `bridge_cap = 96`, `window_cap = 256`) across `F32`, `Bf16`, and `F16`.
//!
//! Run with:
//!   cargo run --release -p narmer-gpu --features rocm --example zero_copy_bench
//!   cargo run --release -p narmer-gpu --features cuda --example zero_copy_bench

#[cfg(any(feature = "rocm", feature = "cuda"))]
fn run_bench() {
    use std::ffi::c_void;
    use std::time::Instant;

    use narmer_core::{NarmerConfig, RopeLayout};
    use narmer_gpu::{
        AnyZeroCopyField, GpuDeviceKind, KvCacheLayout, KvCacheView, KvDtype, ZeroCopyField,
        ZeroCopyStep,
    };

    #[cfg(feature = "rocm")]
    use narmer_gpu::hip::HipBuf as DevBuf;
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    use narmer_gpu::cuda::CudaBuf as DevBuf;

    let cfg = NarmerConfig {
        num_global_layers: 10,
        num_kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        rope_layout: RopeLayout::RotateHalf,
        rope_theta: 10_000_000.0,
        anchor_cap: 128,
        gist_cap: 384,
        recalled_cap: 0,
        bridge_cap: 96,
        window_cap: 256,
        frame_span: 2048,
        ..NarmerConfig::default()
    };
    let max_slots = 1024usize;
    let num_heads = cfg.num_global_layers * cfg.num_kv_heads;
    let layer_elems = max_slots * cfg.num_kv_heads * cfg.head_dim;

    for dtype in [KvDtype::Bf16, KvDtype::F16, KvDtype::F32] {
        let layout = KvCacheLayout::interleaved(cfg.num_kv_heads, cfg.head_dim, dtype);
        let mut dev_k_f32: Vec<DevBuf<f32>> = Vec::new();
        let mut dev_v_f32: Vec<DevBuf<f32>> = Vec::new();
        let mut dev_k_u16: Vec<DevBuf<u16>> = Vec::new();
        let mut dev_v_u16: Vec<DevBuf<u16>> = Vec::new();
        let mut k_ptrs: Vec<*mut c_void> = Vec::new();
        let mut v_ptrs: Vec<*mut c_void> = Vec::new();

        for l in 0..cfg.num_global_layers {
            match dtype {
                KvDtype::F32 => {
                    let mut h = vec![0.0_f32; layer_elems];
                    for (i, x) in h.iter_mut().enumerate() {
                        *x = ((l * 13 + (i % 1024)) as f32 * 0.017).sin();
                    }
                    let bk = DevBuf::from_slice(&h).unwrap();
                    let bv = DevBuf::from_slice(&h).unwrap();
                    k_ptrs.push(bk.as_ptr() as *mut c_void);
                    v_ptrs.push(bv.as_ptr() as *mut c_void);
                    dev_k_f32.push(bk);
                    dev_v_f32.push(bv);
                }
                KvDtype::Bf16 | KvDtype::F16 => {
                    let mut h = vec![0_u16; layer_elems];
                    for (i, x) in h.iter_mut().enumerate() {
                        let f = ((l * 13 + (i % 1024)) as f32 * 0.017).sin();
                        *x = (f.to_bits() >> 16) as u16;
                    }
                    let bk = DevBuf::from_slice(&h).unwrap();
                    let bv = DevBuf::from_slice(&h).unwrap();
                    k_ptrs.push(bk.as_ptr() as *mut c_void);
                    v_ptrs.push(bv.as_ptr() as *mut c_void);
                    dev_k_u16.push(bk);
                    dev_v_u16.push(bv);
                }
            }
        }

        let mut zc = AnyZeroCopyField::new(cfg.clone(), GpuDeviceKind::Auto).unwrap();
        let mut d_bias = DevBuf::<f32>::alloc(num_heads * max_slots).unwrap();
        let kv = KvCacheView::new(&k_ptrs, &v_ptrs, layout)
            .with_attn_bias(d_bias.as_mut_ptr(), max_slots);

        // Seed 384 gist wells in VRAM once.
        unsafe {
            zc.ingest_on_stream(&kv, 128, 384, 128.0, None, 128, std::ptr::null_mut())
                .unwrap();
        }
        zc.device_synchronize().unwrap();

        // Warmup 5 full cycles (ingest 96 -> compact 480->384 -> shift 256 window -> materialize 384 gist).
        for step in 0..5usize {
            let params = ZeroCopyStep {
                evict_slot_start: 512,
                evict_count: 96,
                evict_stored_pos_start: 512.0 + (step as f32) * 96.0,
                evict_true_pos_start: 512 + (step as u64) * 96,
                gist_dst_slot: 128,
                gist_dst_pos_start: 128.0,
                window_src_slot: 608,
                window_dst_slot: 512,
                window_count: 256,
                window_delta_pos: -96.0,
                focus_topic: None,
            };
            unsafe {
                zc.step_on_stream(&kv, &params, std::ptr::null_mut())
                    .unwrap();
            }
        }
        zc.device_synchronize().unwrap();

        let iters = 40usize;
        let t0 = Instant::now();
        for step in 0..iters {
            let params = ZeroCopyStep {
                evict_slot_start: 512,
                evict_count: 96,
                evict_stored_pos_start: 1024.0 + (step as f32) * 96.0,
                evict_true_pos_start: 1024 + (step as u64) * 96,
                gist_dst_slot: 128,
                gist_dst_pos_start: 128.0,
                window_src_slot: 608,
                window_dst_slot: 512,
                window_count: 256,
                window_delta_pos: -96.0,
                focus_topic: None,
            };
            unsafe {
                zc.step_on_stream(&kv, &params, std::ptr::null_mut())
                    .unwrap();
            }
        }
        zc.device_synchronize().unwrap();
        let full_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // Also measure ingest + compact only (excluding window shift + materialize) for apples-to-apples
        // comparison with host-assisted compaction.
        let t1 = Instant::now();
        for step in 0..iters {
            unsafe {
                zc.ingest_on_stream(
                    &kv,
                    512,
                    96,
                    5000.0 + (step as f32) * 96.0,
                    None,
                    5000 + (step as u64) * 96,
                    std::ptr::null_mut(),
                )
                .unwrap();
                zc.compact_on_stream(None, std::ptr::null_mut()).unwrap();
            }
        }
        zc.device_synchronize().unwrap();
        let compact_only_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        println!(
            "[{}] dtype={dtype:?} (20 heads, 480->384 gist + 256 win): ingest+compact={compact_only_us:.1} us | full_zero_copy_cycle={full_us:.1} us ({:.0} tok/s)",
            zc.backend_name(),
            96.0 / (full_us * 1e-6)
        );
        let _ = (&dev_k_f32, &dev_v_f32, &dev_k_u16, &dev_v_u16);
    }
}

#[cfg(not(any(feature = "rocm", feature = "cuda")))]
fn run_bench() {
    eprintln!("Build with --features rocm or --features cuda to run zero_copy_bench.");
}

fn main() {
    run_bench();
}
