//! Safe ROCm/HIP GPU runtime bindings for `narmer` Tier 1 kernels (`--features rocm`).

use std::ffi::c_void;
use std::ptr;

use narmer_core::NarmerConfig;

use crate::{KvCacheLayout, NmMergeParams};
pub use crate::backend::{
    GpuBackend, GpuBuf, GpuDenseScorer, GpuFieldCompactor, GpuZeroCopyField, NmPairResult,
};

const HIP_MEMCPY_HOST_TO_DEVICE: i32 = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: i32 = 2;

unsafe extern "C" {
    fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
    fn hipFree(ptr: *mut c_void) -> i32;
    fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
    fn hipHostFree(ptr: *mut c_void) -> i32;
    fn hipMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: i32) -> i32;
    fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: i32,
        stream: *mut c_void,
    ) -> i32;
    fn hipMemcpy2D(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
        kind: i32,
    ) -> i32;
    fn hipMemcpy2DAsync(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
        kind: i32,
        stream: *mut c_void,
    ) -> i32;
    fn hipDeviceSynchronize() -> i32;

    fn nm_hip_launch_inv_rope_bridge(
        k_post_batch: *const f32,
        stored_pos: *const f32,
        inv_freq: *const f32,
        k_pre_out: *mut f32,
        k_norm_out: *mut f32,
        batch_count: u32,
        head_dim: u32,
        rotary_dim: u32,
        rope_layout: u32,
        stream: *mut c_void,
    ) -> i32;

    fn nm_hip_launch_merge_to_budget(
        k_pre: *mut f32,
        v_gist: *mut f32,
        k_norm: *mut f32,
        mass: *mut f32,
        true_pos: *mut f64,
        read_ema: *mut f32,
        topics: *mut u16,
        row_best: *mut NmPairResult,
        global_best: *mut NmPairResult,
        n_start: u32,
        target_cap: u32,
        head_dim: u32,
        params: NmMergeParams,
        stream: *mut c_void,
    ) -> i32;

    fn nm_hip_launch_materialize_frame(
        k_src: *const f32,
        v_src: *const f32,
        delta_pos: *const f32,
        slot_mass: *const f32,
        inv_freq: *const f32,
        k_frame_out: *mut f32,
        v_frame_out: *mut f32,
        attn_bias_out: *mut f32,
        n_slots: u32,
        head_dim: u32,
        rotary_dim: u32,
        rope_layout: u32,
        mass_bias_alpha: f32,
        mass_bias_max: f32,
        stream: *mut c_void,
    ) -> i32;

    fn nm_hip_launch_inv_rope_bridge_batched(
        k_post_batch: *const f32,
        stored_pos: *const f32,
        inv_freq: *const f32,
        k_pre_out: *mut f32,
        k_norm_out: *mut f32,
        num_heads: u32,
        batch_count: u32,
        pos_stride: u32,
        head_dim: u32,
        rotary_dim: u32,
        rope_layout: u32,
        stream: *mut c_void,
    ) -> i32;

    fn nm_hip_launch_merge_to_budget_batched(
        k_pre: *mut f32,
        v_gist: *mut f32,
        k_norm: *mut f32,
        mass: *mut f32,
        true_pos: *mut f64,
        read_ema: *mut f32,
        topics: *mut u16,
        row_best: *mut NmPairResult,
        global_best: *mut NmPairResult,
        num_heads: u32,
        n_start: u32,
        target_cap: u32,
        head_dim: u32,
        params: NmMergeParams,
        stream: *mut c_void,
    ) -> i32;

    fn nm_hip_launch_materialize_frame_batched(
        k_src: *const f32,
        v_src: *const f32,
        delta_pos: *const f32,
        slot_mass: *const f32,
        inv_freq: *const f32,
        k_frame_out: *mut f32,
        v_frame_out: *mut f32,
        attn_bias_out: *mut f32,
        num_heads: u32,
        n_slots: u32,
        delta_stride: u32,
        head_dim: u32,
        rotary_dim: u32,
        rope_layout: u32,
        mass_bias_alpha: f32,
        mass_bias_max: f32,
        stream: *mut c_void,
    ) -> i32;

    fn nm_hip_launch_dense_score_batch(
        queries: *const f32,
        docs: *const f32,
        scores_out: *mut f32,
        num_queries: u32,
        num_docs: u32,
        dim: u32,
        stream: *mut c_void,
    ) -> i32;

    fn nm_hip_launch_ingest_kv_cache_batched(
        layer_k_ptrs: *const *const c_void,
        layer_v_ptrs: *const *const c_void,
        stored_pos_arr: *const f32,
        inv_freq: *const f32,
        k_pre_wells: *mut f32,
        v_wells: *mut f32,
        k_norm_wells: *mut f32,
        mass_wells: *mut f32,
        true_pos_wells: *mut f64,
        read_ema_wells: *mut f32,
        topic_wells: *mut u16,
        num_global_layers: u32,
        num_kv_heads: u32,
        kv_slot_stride: u64,
        kv_head_stride: u64,
        kv_dtype: u32,
        src_slot_start: u32,
        count: u32,
        stored_pos_start: f32,
        true_pos_start: u64,
        well_stride: u32,
        dst_well_offset: u32,
        head_dim: u32,
        rotary_dim: u32,
        rope_layout: u32,
        stream: *mut c_void,
    ) -> i32;

    fn nm_hip_launch_materialize_wells_to_kv_cache_batched(
        k_pre_wells: *const f32,
        v_wells: *const f32,
        mass_wells: *const f32,
        delta_pos: *const f32,
        inv_freq: *const f32,
        layer_k_ptrs: *const *mut c_void,
        layer_v_ptrs: *const *mut c_void,
        attn_bias_out: *mut f32,
        num_global_layers: u32,
        num_kv_heads: u32,
        kv_slot_stride: u64,
        kv_head_stride: u64,
        kv_dtype: u32,
        well_stride: u32,
        src_well_offset: u32,
        dst_slot_start: u32,
        n_slots: u32,
        bias_stride: u32,
        dst_pos_start: f32,
        head_dim: u32,
        rotary_dim: u32,
        rope_layout: u32,
        mass_bias_alpha: f32,
        mass_bias_max: f32,
        stream: *mut c_void,
    ) -> i32;

    fn nm_hip_launch_shift_kv_cache_batched(
        src_k_ptrs: *const *const c_void,
        src_v_ptrs: *const *const c_void,
        dst_k_ptrs: *const *mut c_void,
        dst_v_ptrs: *const *mut c_void,
        inv_freq: *const f32,
        num_global_layers: u32,
        num_kv_heads: u32,
        src_slot_stride: u64,
        src_head_stride: u64,
        src_dtype: u32,
        src_slot_start: u32,
        dst_slot_stride: u64,
        dst_head_stride: u64,
        dst_dtype: u32,
        dst_slot_start: u32,
        count: u32,
        delta_pos: f32,
        head_dim: u32,
        rotary_dim: u32,
        rope_layout: u32,
        stream: *mut c_void,
    ) -> i32;

    fn nm_hip_launch_repack_wells_batched(
        src_k: *const f32,
        src_v: *const f32,
        src_kn: *const f32,
        src_m: *const f32,
        src_tp: *const f64,
        src_r: *const f32,
        src_t: *const u16,
        dst_k: *mut f32,
        dst_v: *mut f32,
        dst_kn: *mut f32,
        dst_m: *mut f32,
        dst_tp: *mut f64,
        dst_r: *mut f32,
        dst_t: *mut u16,
        num_heads: u32,
        src_stride: u32,
        dst_stride: u32,
        count: u32,
        head_dim: u32,
        stream: *mut c_void,
    ) -> i32;
}

/// Marker type for the ROCm/HIP [`GpuBackend`].
pub struct HipBackend;

impl GpuBackend for HipBackend {
    const NAME: &'static str = "HIP";

    unsafe fn malloc(ptr_out: *mut *mut c_void, bytes: usize) -> i32 {
        unsafe { hipMalloc(ptr_out, bytes) }
    }

    unsafe fn free(ptr: *mut c_void) -> i32 {
        unsafe { hipFree(ptr) }
    }

    unsafe fn host_malloc(ptr_out: *mut *mut c_void, bytes: usize) -> i32 {
        unsafe { hipHostMalloc(ptr_out, bytes, 0) }
    }

    unsafe fn host_free(ptr: *mut c_void) -> i32 {
        unsafe { hipHostFree(ptr) }
    }

    unsafe fn memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32 {
        unsafe { hipMemcpy(dst, src, bytes, HIP_MEMCPY_HOST_TO_DEVICE) }
    }

    unsafe fn memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32 {
        unsafe { hipMemcpyAsync(dst, src, bytes, HIP_MEMCPY_HOST_TO_DEVICE, ptr::null_mut()) }
    }

    unsafe fn memcpy_h2d_on_stream(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32 {
        unsafe { hipMemcpyAsync(dst, src, bytes, HIP_MEMCPY_HOST_TO_DEVICE, stream) }
    }

    unsafe fn memcpy_h2d_2d(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
    ) -> i32 {
        unsafe { hipMemcpy2D(dst, dpitch, src, spitch, width, height, HIP_MEMCPY_HOST_TO_DEVICE) }
    }

    unsafe fn memcpy_h2d_2d_async(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
    ) -> i32 {
        unsafe {
            hipMemcpy2DAsync(
                dst,
                dpitch,
                src,
                spitch,
                width,
                height,
                HIP_MEMCPY_HOST_TO_DEVICE,
                ptr::null_mut(),
            )
        }
    }

    unsafe fn memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32 {
        unsafe { hipMemcpy(dst, src, bytes, HIP_MEMCPY_DEVICE_TO_HOST) }
    }

    unsafe fn memcpy_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32 {
        unsafe { hipMemcpyAsync(dst, src, bytes, HIP_MEMCPY_DEVICE_TO_HOST, ptr::null_mut()) }
    }

    fn device_synchronize() -> Result<(), i32> {
        device_synchronize()
    }

    unsafe fn launch_merge_to_budget_batched_async(
        k_pre: &mut HipBuf<f32>,
        v: &mut HipBuf<f32>,
        k_norm: &mut HipBuf<f32>,
        mass: &mut HipBuf<f32>,
        true_pos: &mut HipBuf<f64>,
        read_ema: &mut HipBuf<f32>,
        topics: &mut HipBuf<u16>,
        row_best: &mut HipBuf<NmPairResult>,
        global_best: &mut HipBuf<NmPairResult>,
        num_heads: usize,
        n_wells: usize,
        target_cap: usize,
        cfg: &NarmerConfig,
        focus_topic: Option<u16>,
    ) -> Result<(), i32> {
        unsafe {
            launch_merge_to_budget_batched_on_stream(
                k_pre,
                v,
                k_norm,
                mass,
                true_pos,
                read_ema,
                topics,
                row_best,
                global_best,
                num_heads,
                n_wells,
                target_cap,
                cfg,
                focus_topic,
                ptr::null_mut(),
            )
        }
    }

    fn launch_merge_to_budget_batched(
        k_pre: &mut HipBuf<f32>,
        v: &mut HipBuf<f32>,
        k_norm: &mut HipBuf<f32>,
        mass: &mut HipBuf<f32>,
        true_pos: &mut HipBuf<f64>,
        read_ema: &mut HipBuf<f32>,
        topics: &mut HipBuf<u16>,
        row_best: &mut HipBuf<NmPairResult>,
        global_best: &mut HipBuf<NmPairResult>,
        num_heads: usize,
        n_wells: usize,
        target_cap: usize,
        cfg: &NarmerConfig,
        focus_topic: Option<u16>,
    ) -> Result<(), i32> {
        launch_merge_to_budget_batched(
            k_pre,
            v,
            k_norm,
            mass,
            true_pos,
            read_ema,
            topics,
            row_best,
            global_best,
            num_heads,
            n_wells,
            target_cap,
            cfg,
            focus_topic,
        )
    }

    unsafe fn launch_merge_to_budget_batched_on_stream(
        k_pre: &mut HipBuf<f32>,
        v: &mut HipBuf<f32>,
        k_norm: &mut HipBuf<f32>,
        mass: &mut HipBuf<f32>,
        true_pos: &mut HipBuf<f64>,
        read_ema: &mut HipBuf<f32>,
        topics: &mut HipBuf<u16>,
        row_best: &mut HipBuf<NmPairResult>,
        global_best: &mut HipBuf<NmPairResult>,
        num_heads: usize,
        n_wells: usize,
        target_cap: usize,
        cfg: &NarmerConfig,
        focus_topic: Option<u16>,
        stream: *mut c_void,
    ) -> Result<(), i32> {
        unsafe {
            launch_merge_to_budget_batched_on_stream(
                k_pre,
                v,
                k_norm,
                mass,
                true_pos,
                read_ema,
                topics,
                row_best,
                global_best,
                num_heads,
                n_wells,
                target_cap,
                cfg,
                focus_topic,
                stream,
            )
        }
    }

    unsafe fn launch_ingest_kv_cache_batched(
        layer_k_ptrs: *const *const c_void,
        layer_v_ptrs: *const *const c_void,
        stored_pos_arr: *const f32,
        inv_freq: &HipBuf<f32>,
        k_pre_wells: &mut HipBuf<f32>,
        v_wells: &mut HipBuf<f32>,
        k_norm_wells: &mut HipBuf<f32>,
        mass_wells: &mut HipBuf<f32>,
        true_pos_wells: &mut HipBuf<f64>,
        read_ema_wells: &mut HipBuf<f32>,
        topic_wells: &mut HipBuf<u16>,
        num_global_layers: usize,
        num_kv_heads: usize,
        layout: KvCacheLayout,
        src_slot_start: usize,
        count: usize,
        stored_pos_start: f32,
        true_pos_start: u64,
        well_stride: usize,
        dst_well_offset: usize,
        cfg: &NarmerConfig,
        stream: *mut c_void,
    ) -> Result<(), i32> {
        let rc = unsafe {
            nm_hip_launch_ingest_kv_cache_batched(
                layer_k_ptrs,
                layer_v_ptrs,
                stored_pos_arr,
                inv_freq.as_ptr(),
                k_pre_wells.as_mut_ptr(),
                v_wells.as_mut_ptr(),
                k_norm_wells.as_mut_ptr(),
                mass_wells.as_mut_ptr(),
                true_pos_wells.as_mut_ptr(),
                read_ema_wells.as_mut_ptr(),
                topic_wells.as_mut_ptr(),
                num_global_layers as u32,
                num_kv_heads as u32,
                layout.slot_stride,
                layout.head_stride,
                layout.dtype as u32,
                src_slot_start as u32,
                count as u32,
                stored_pos_start,
                true_pos_start,
                well_stride as u32,
                dst_well_offset as u32,
                cfg.head_dim as u32,
                cfg.rotary_dim as u32,
                cfg.rope_layout as u32,
                stream,
            )
        };
        if rc != 0 { Err(rc) } else { Ok(()) }
    }

    unsafe fn launch_materialize_wells_to_kv_cache_batched(
        k_pre_wells: &HipBuf<f32>,
        v_wells: &HipBuf<f32>,
        mass_wells: &HipBuf<f32>,
        delta_pos: *const f32,
        inv_freq: &HipBuf<f32>,
        layer_k_ptrs: *const *mut c_void,
        layer_v_ptrs: *const *mut c_void,
        attn_bias_out: *mut f32,
        num_global_layers: usize,
        num_kv_heads: usize,
        layout: KvCacheLayout,
        well_stride: usize,
        src_well_offset: usize,
        dst_slot_start: usize,
        n_slots: usize,
        bias_stride: usize,
        dst_pos_start: f32,
        cfg: &NarmerConfig,
        stream: *mut c_void,
    ) -> Result<(), i32> {
        let rc = unsafe {
            nm_hip_launch_materialize_wells_to_kv_cache_batched(
                k_pre_wells.as_ptr(),
                v_wells.as_ptr(),
                mass_wells.as_ptr(),
                delta_pos,
                inv_freq.as_ptr(),
                layer_k_ptrs,
                layer_v_ptrs,
                attn_bias_out,
                num_global_layers as u32,
                num_kv_heads as u32,
                layout.slot_stride,
                layout.head_stride,
                layout.dtype as u32,
                well_stride as u32,
                src_well_offset as u32,
                dst_slot_start as u32,
                n_slots as u32,
                bias_stride as u32,
                dst_pos_start,
                cfg.head_dim as u32,
                cfg.rotary_dim as u32,
                cfg.rope_layout as u32,
                cfg.mass_bias_alpha,
                cfg.mass_bias_max,
                stream,
            )
        };
        if rc != 0 { Err(rc) } else { Ok(()) }
    }

    unsafe fn launch_shift_kv_cache_batched(
        src_k_ptrs: *const *const c_void,
        src_v_ptrs: *const *const c_void,
        dst_k_ptrs: *const *mut c_void,
        dst_v_ptrs: *const *mut c_void,
        inv_freq: &HipBuf<f32>,
        num_global_layers: usize,
        num_kv_heads: usize,
        src_layout: KvCacheLayout,
        src_slot_start: usize,
        dst_layout: KvCacheLayout,
        dst_slot_start: usize,
        count: usize,
        delta_pos: f32,
        cfg: &NarmerConfig,
        stream: *mut c_void,
    ) -> Result<(), i32> {
        let rc = unsafe {
            nm_hip_launch_shift_kv_cache_batched(
                src_k_ptrs,
                src_v_ptrs,
                dst_k_ptrs,
                dst_v_ptrs,
                inv_freq.as_ptr(),
                num_global_layers as u32,
                num_kv_heads as u32,
                src_layout.slot_stride,
                src_layout.head_stride,
                src_layout.dtype as u32,
                src_slot_start as u32,
                dst_layout.slot_stride,
                dst_layout.head_stride,
                dst_layout.dtype as u32,
                dst_slot_start as u32,
                count as u32,
                delta_pos,
                cfg.head_dim as u32,
                cfg.rotary_dim as u32,
                cfg.rope_layout as u32,
                stream,
            )
        };
        if rc != 0 { Err(rc) } else { Ok(()) }
    }

    unsafe fn launch_repack_wells_batched(
        src_k: &HipBuf<f32>,
        src_v: &HipBuf<f32>,
        src_kn: &HipBuf<f32>,
        src_m: &HipBuf<f32>,
        src_tp: &HipBuf<f64>,
        src_r: &HipBuf<f32>,
        src_t: &HipBuf<u16>,
        dst_k: &mut HipBuf<f32>,
        dst_v: &mut HipBuf<f32>,
        dst_kn: &mut HipBuf<f32>,
        dst_m: &mut HipBuf<f32>,
        dst_tp: &mut HipBuf<f64>,
        dst_r: &mut HipBuf<f32>,
        dst_t: &mut HipBuf<u16>,
        num_heads: usize,
        src_stride: usize,
        dst_stride: usize,
        count: usize,
        head_dim: usize,
        stream: *mut c_void,
    ) -> Result<(), i32> {
        let rc = unsafe {
            nm_hip_launch_repack_wells_batched(
                src_k.as_ptr(),
                src_v.as_ptr(),
                src_kn.as_ptr(),
                src_m.as_ptr(),
                src_tp.as_ptr(),
                src_r.as_ptr(),
                src_t.as_ptr(),
                dst_k.as_mut_ptr(),
                dst_v.as_mut_ptr(),
                dst_kn.as_mut_ptr(),
                dst_m.as_mut_ptr(),
                dst_tp.as_mut_ptr(),
                dst_r.as_mut_ptr(),
                dst_t.as_mut_ptr(),
                num_heads as u32,
                src_stride as u32,
                dst_stride as u32,
                count as u32,
                head_dim as u32,
                stream,
            )
        };
        if rc != 0 { Err(rc) } else { Ok(()) }
    }

    fn launch_dense_score_batch(
        queries: &HipBuf<f32>,
        docs: &HipBuf<f32>,
        scores_out: &mut HipBuf<f32>,
        num_queries: usize,
        num_docs: usize,
        dim: usize,
    ) -> Result<(), i32> {
        launch_dense_score_batch(queries, docs, scores_out, num_queries, num_docs, dim)
    }
}

/// Owned GPU buffer allocated via `hipMalloc`.
pub type HipBuf<T> = GpuBuf<HipBackend, T>;

/// Reusable ROCm/HIP workspace for batched multi-head `SemanticField` compaction on GPU.
pub type HipFieldCompactor = GpuFieldCompactor<HipBackend>;

/// GPU VRAM-resident orbital dense similarity scorer (`Q @ D^T`) over ROCm/HIP.
pub type HipDenseScorer = GpuDenseScorer<HipBackend>;

/// 100% zero-copy GPU-to-GPU Tier 1 field workspace over ROCm/HIP (native FP32/BF16/FP16 KV caches).
pub type HipZeroCopyField = GpuZeroCopyField<HipBackend>;

/// Synchronizes the active HIP device.
pub fn device_synchronize() -> Result<(), i32> {
    let sync = unsafe { hipDeviceSynchronize() };
    if sync != 0 { Err(sync) } else { Ok(()) }
}

/// Enqueues `nm_inv_rope_bridge` on `stream` without host synchronization.
///
/// # Safety
/// `stream` must be null (default stream) or a valid `hipStream_t` handle, and all passed
/// buffers must remain live until `stream` completes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_inv_rope_bridge_on_stream(
    k_post: &HipBuf<f32>,
    stored_pos: &HipBuf<f32>,
    inv_freq: &HipBuf<f32>,
    k_pre_out: &mut HipBuf<f32>,
    k_norm_out: &mut HipBuf<f32>,
    batch_count: usize,
    cfg: &NarmerConfig,
    stream: *mut c_void,
) -> Result<(), i32> {
    let rc = unsafe {
        nm_hip_launch_inv_rope_bridge(
            k_post.as_ptr(),
            stored_pos.as_ptr(),
            inv_freq.as_ptr(),
            k_pre_out.as_mut_ptr(),
            k_norm_out.as_mut_ptr(),
            batch_count as u32,
            cfg.head_dim as u32,
            cfg.rotary_dim as u32,
            cfg.rope_layout as u32,
            stream,
        )
    };
    if rc != 0 { Err(rc) } else { Ok(()) }
}

/// Runs `nm_inv_rope_bridge` on GPU for `batch_count` flushed bridge keys.
#[allow(clippy::too_many_arguments)]
pub fn launch_inv_rope_bridge(
    k_post: &HipBuf<f32>,
    stored_pos: &HipBuf<f32>,
    inv_freq: &HipBuf<f32>,
    k_pre_out: &mut HipBuf<f32>,
    k_norm_out: &mut HipBuf<f32>,
    batch_count: usize,
    cfg: &NarmerConfig,
) -> Result<(), i32> {
    unsafe {
        launch_inv_rope_bridge_on_stream(
            k_post,
            stored_pos,
            inv_freq,
            k_pre_out,
            k_norm_out,
            batch_count,
            cfg,
            ptr::null_mut(),
        )?;
    }
    device_synchronize()
}

/// Enqueues `n_start -> target_cap` compaction on `stream` without host synchronization.
///
/// # Safety
/// `stream` must be null (default stream) or a valid `hipStream_t` handle, and all passed
/// buffers must remain live until `stream` completes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_merge_to_budget_on_stream(
    k_pre: &mut HipBuf<f32>,
    v_gist: &mut HipBuf<f32>,
    k_norm: &mut HipBuf<f32>,
    mass: &mut HipBuf<f32>,
    true_pos: &mut HipBuf<f64>,
    read_ema: &mut HipBuf<f32>,
    topics: &mut HipBuf<u16>,
    row_best: &mut HipBuf<NmPairResult>,
    global_best: &mut HipBuf<NmPairResult>,
    n_start: usize,
    target_cap: usize,
    cfg: &NarmerConfig,
    focus_topic: Option<u16>,
    stream: *mut c_void,
) -> Result<(), i32> {
    let params = NmMergeParams::from_config(cfg, focus_topic);
    let rc = unsafe {
        nm_hip_launch_merge_to_budget(
            k_pre.as_mut_ptr(),
            v_gist.as_mut_ptr(),
            k_norm.as_mut_ptr(),
            mass.as_mut_ptr(),
            true_pos.as_mut_ptr(),
            read_ema.as_mut_ptr(),
            topics.as_mut_ptr(),
            row_best.as_mut_ptr(),
            global_best.as_mut_ptr(),
            n_start as u32,
            target_cap as u32,
            cfg.head_dim as u32,
            params,
            stream,
        )
    };
    if rc != 0 { Err(rc) } else { Ok(()) }
}

/// Runs `n_start -> target_cap` merge steps on GPU and synchronizes the device.
#[allow(clippy::too_many_arguments)]
pub fn launch_merge_to_budget(
    k_pre: &mut HipBuf<f32>,
    v_gist: &mut HipBuf<f32>,
    k_norm: &mut HipBuf<f32>,
    mass: &mut HipBuf<f32>,
    true_pos: &mut HipBuf<f64>,
    read_ema: &mut HipBuf<f32>,
    topics: &mut HipBuf<u16>,
    row_best: &mut HipBuf<NmPairResult>,
    global_best: &mut HipBuf<NmPairResult>,
    n_start: usize,
    target_cap: usize,
    cfg: &NarmerConfig,
    focus_topic: Option<u16>,
) -> Result<(), i32> {
    unsafe {
        launch_merge_to_budget_on_stream(
            k_pre,
            v_gist,
            k_norm,
            mass,
            true_pos,
            read_ema,
            topics,
            row_best,
            global_best,
            n_start,
            target_cap,
            cfg,
            focus_topic,
            ptr::null_mut(),
        )?;
    }
    device_synchronize()
}

/// Enqueues `nm_materialize_frame_rope` on `stream` without host synchronization.
///
/// # Safety
/// `stream` must be null (default stream) or a valid `hipStream_t` handle, and all passed
/// buffers must remain live until `stream` completes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_materialize_frame_on_stream(
    k_src: &HipBuf<f32>,
    v_src: &HipBuf<f32>,
    delta_pos: &HipBuf<f32>,
    slot_mass: &HipBuf<f32>,
    inv_freq: &HipBuf<f32>,
    k_frame_out: &mut HipBuf<f32>,
    v_frame_out: &mut HipBuf<f32>,
    attn_bias_out: &mut HipBuf<f32>,
    n_slots: usize,
    cfg: &NarmerConfig,
    stream: *mut c_void,
) -> Result<(), i32> {
    let rc = unsafe {
        nm_hip_launch_materialize_frame(
            k_src.as_ptr(),
            v_src.as_ptr(),
            delta_pos.as_ptr(),
            slot_mass.as_ptr(),
            inv_freq.as_ptr(),
            k_frame_out.as_mut_ptr(),
            v_frame_out.as_mut_ptr(),
            attn_bias_out.as_mut_ptr(),
            n_slots as u32,
            cfg.head_dim as u32,
            cfg.rotary_dim as u32,
            cfg.rope_layout as u32,
            cfg.mass_bias_alpha,
            cfg.mass_bias_max,
            stream,
        )
    };
    if rc != 0 { Err(rc) } else { Ok(()) }
}

/// Runs `nm_materialize_frame_rope` on GPU producing rotated `(K_frame, V_frame)` and `attn_bias`.
#[allow(clippy::too_many_arguments)]
pub fn launch_materialize_frame(
    k_src: &HipBuf<f32>,
    v_src: &HipBuf<f32>,
    delta_pos: &HipBuf<f32>,
    slot_mass: &HipBuf<f32>,
    inv_freq: &HipBuf<f32>,
    k_frame_out: &mut HipBuf<f32>,
    v_frame_out: &mut HipBuf<f32>,
    attn_bias_out: &mut HipBuf<f32>,
    n_slots: usize,
    cfg: &NarmerConfig,
) -> Result<(), i32> {
    unsafe {
        launch_materialize_frame_on_stream(
            k_src,
            v_src,
            delta_pos,
            slot_mass,
            inv_freq,
            k_frame_out,
            v_frame_out,
            attn_bias_out,
            n_slots,
            cfg,
            ptr::null_mut(),
        )?;
    }
    device_synchronize()
}

/// Enqueues batched multi-head `nm_inv_rope_bridge_batched` on `stream` without host sync.
///
/// # Safety
/// `stream` must be null (default stream) or a valid `hipStream_t` handle, and all passed
/// buffers must remain live until `stream` completes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_inv_rope_bridge_batched_on_stream(
    k_post: &HipBuf<f32>,
    stored_pos: &HipBuf<f32>,
    inv_freq: &HipBuf<f32>,
    k_pre_out: &mut HipBuf<f32>,
    k_norm_out: &mut HipBuf<f32>,
    num_heads: usize,
    batch_count: usize,
    pos_stride: usize,
    cfg: &NarmerConfig,
    stream: *mut c_void,
) -> Result<(), i32> {
    let rc = unsafe {
        nm_hip_launch_inv_rope_bridge_batched(
            k_post.as_ptr(),
            stored_pos.as_ptr(),
            inv_freq.as_ptr(),
            k_pre_out.as_mut_ptr(),
            k_norm_out.as_mut_ptr(),
            num_heads as u32,
            batch_count as u32,
            pos_stride as u32,
            cfg.head_dim as u32,
            cfg.rotary_dim as u32,
            cfg.rope_layout as u32,
            stream,
        )
    };
    if rc != 0 { Err(rc) } else { Ok(()) }
}

/// Runs batched multi-head `nm_inv_rope_bridge_batched` across `num_heads` heads in one launch.
/// Set `pos_stride = 0` when all heads share `stored_pos[0..batch_count)`, or `batch_count` when
/// each head has its own `[num_heads, batch_count]` position array.
#[allow(clippy::too_many_arguments)]
pub fn launch_inv_rope_bridge_batched(
    k_post: &HipBuf<f32>,
    stored_pos: &HipBuf<f32>,
    inv_freq: &HipBuf<f32>,
    k_pre_out: &mut HipBuf<f32>,
    k_norm_out: &mut HipBuf<f32>,
    num_heads: usize,
    batch_count: usize,
    pos_stride: usize,
    cfg: &NarmerConfig,
) -> Result<(), i32> {
    unsafe {
        launch_inv_rope_bridge_batched_on_stream(
            k_post,
            stored_pos,
            inv_freq,
            k_pre_out,
            k_norm_out,
            num_heads,
            batch_count,
            pos_stride,
            cfg,
            ptr::null_mut(),
        )?;
    }
    device_synchronize()
}

/// Enqueues batched multi-head compaction on `stream` without host synchronization.
///
/// # Safety
/// `stream` must be null (default stream) or a valid `hipStream_t` handle, and all passed
/// buffers must remain live until `stream` completes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_merge_to_budget_batched_on_stream(
    k_pre: &mut HipBuf<f32>,
    v_gist: &mut HipBuf<f32>,
    k_norm: &mut HipBuf<f32>,
    mass: &mut HipBuf<f32>,
    true_pos: &mut HipBuf<f64>,
    read_ema: &mut HipBuf<f32>,
    topics: &mut HipBuf<u16>,
    row_best: &mut HipBuf<NmPairResult>,
    global_best: &mut HipBuf<NmPairResult>,
    num_heads: usize,
    n_start: usize,
    target_cap: usize,
    cfg: &NarmerConfig,
    focus_topic: Option<u16>,
    stream: *mut c_void,
) -> Result<(), i32> {
    let params = NmMergeParams::from_config(cfg, focus_topic);
    let rc = unsafe {
        nm_hip_launch_merge_to_budget_batched(
            k_pre.as_mut_ptr(),
            v_gist.as_mut_ptr(),
            k_norm.as_mut_ptr(),
            mass.as_mut_ptr(),
            true_pos.as_mut_ptr(),
            read_ema.as_mut_ptr(),
            topics.as_mut_ptr(),
            row_best.as_mut_ptr(),
            global_best.as_mut_ptr(),
            num_heads as u32,
            n_start as u32,
            target_cap as u32,
            cfg.head_dim as u32,
            params,
            stream,
        )
    };
    if rc != 0 { Err(rc) } else { Ok(()) }
}

/// Runs batched multi-head `n_start -> target_cap` compaction across `num_heads` heads in parallel.
#[allow(clippy::too_many_arguments)]
pub fn launch_merge_to_budget_batched(
    k_pre: &mut HipBuf<f32>,
    v_gist: &mut HipBuf<f32>,
    k_norm: &mut HipBuf<f32>,
    mass: &mut HipBuf<f32>,
    true_pos: &mut HipBuf<f64>,
    read_ema: &mut HipBuf<f32>,
    topics: &mut HipBuf<u16>,
    row_best: &mut HipBuf<NmPairResult>,
    global_best: &mut HipBuf<NmPairResult>,
    num_heads: usize,
    n_start: usize,
    target_cap: usize,
    cfg: &NarmerConfig,
    focus_topic: Option<u16>,
) -> Result<(), i32> {
    unsafe {
        launch_merge_to_budget_batched_on_stream(
            k_pre,
            v_gist,
            k_norm,
            mass,
            true_pos,
            read_ema,
            topics,
            row_best,
            global_best,
            num_heads,
            n_start,
            target_cap,
            cfg,
            focus_topic,
            ptr::null_mut(),
        )?;
    }
    device_synchronize()
}

/// Enqueues batched multi-head `nm_materialize_frame_rope_batched` on `stream` without host sync.
///
/// # Safety
/// `stream` must be null (default stream) or a valid `hipStream_t` handle, and all passed
/// buffers must remain live until `stream` completes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_materialize_frame_batched_on_stream(
    k_src: &HipBuf<f32>,
    v_src: &HipBuf<f32>,
    delta_pos: &HipBuf<f32>,
    slot_mass: &HipBuf<f32>,
    inv_freq: &HipBuf<f32>,
    k_frame_out: &mut HipBuf<f32>,
    v_frame_out: &mut HipBuf<f32>,
    attn_bias_out: &mut HipBuf<f32>,
    num_heads: usize,
    n_slots: usize,
    delta_stride: usize,
    cfg: &NarmerConfig,
    stream: *mut c_void,
) -> Result<(), i32> {
    let rc = unsafe {
        nm_hip_launch_materialize_frame_batched(
            k_src.as_ptr(),
            v_src.as_ptr(),
            delta_pos.as_ptr(),
            slot_mass.as_ptr(),
            inv_freq.as_ptr(),
            k_frame_out.as_mut_ptr(),
            v_frame_out.as_mut_ptr(),
            attn_bias_out.as_mut_ptr(),
            num_heads as u32,
            n_slots as u32,
            delta_stride as u32,
            cfg.head_dim as u32,
            cfg.rotary_dim as u32,
            cfg.rope_layout as u32,
            cfg.mass_bias_alpha,
            cfg.mass_bias_max,
            stream,
        )
    };
    if rc != 0 { Err(rc) } else { Ok(()) }
}

/// Runs batched multi-head `nm_materialize_frame_rope_batched` across `num_heads` heads in one launch.
/// Set `delta_stride = 0` when all heads share `delta_pos[0..n_slots)`, or `n_slots` for per-head deltas.
#[allow(clippy::too_many_arguments)]
pub fn launch_materialize_frame_batched(
    k_src: &HipBuf<f32>,
    v_src: &HipBuf<f32>,
    delta_pos: &HipBuf<f32>,
    slot_mass: &HipBuf<f32>,
    inv_freq: &HipBuf<f32>,
    k_frame_out: &mut HipBuf<f32>,
    v_frame_out: &mut HipBuf<f32>,
    attn_bias_out: &mut HipBuf<f32>,
    num_heads: usize,
    n_slots: usize,
    delta_stride: usize,
    cfg: &NarmerConfig,
) -> Result<(), i32> {
    unsafe {
        launch_materialize_frame_batched_on_stream(
            k_src,
            v_src,
            delta_pos,
            slot_mass,
            inv_freq,
            k_frame_out,
            v_frame_out,
            attn_bias_out,
            num_heads,
            n_slots,
            delta_stride,
            cfg,
            ptr::null_mut(),
        )?;
    }
    device_synchronize()
}

/// Launches `nm_dense_score_batch` asynchronously on `stream` without synchronizing.
///
/// # Safety
/// `stream` must be null (default stream) or a valid `hipStream_t`.
pub unsafe fn launch_dense_score_batch_on_stream(
    queries: &HipBuf<f32>,
    docs: &HipBuf<f32>,
    scores_out: &mut HipBuf<f32>,
    num_queries: usize,
    num_docs: usize,
    dim: usize,
    stream: *mut c_void,
) -> Result<(), i32> {
    let rc = unsafe {
        nm_hip_launch_dense_score_batch(
            queries.as_ptr(),
            docs.as_ptr(),
            scores_out.as_mut_ptr(),
            num_queries as u32,
            num_docs as u32,
            dim as u32,
            stream,
        )
    };
    if rc != 0 { Err(rc) } else { Ok(()) }
}

/// Runs `nm_dense_score_batch` (`Q @ D^T`) on the active ROCm GPU and synchronizes.
pub fn launch_dense_score_batch(
    queries: &HipBuf<f32>,
    docs: &HipBuf<f32>,
    scores_out: &mut HipBuf<f32>,
    num_queries: usize,
    num_docs: usize,
    dim: usize,
) -> Result<(), i32> {
    unsafe {
        launch_dense_score_batch_on_stream(
            queries,
            docs,
            scores_out,
            num_queries,
            num_docs,
            dim,
            ptr::null_mut(),
        )?;
    }
    device_synchronize()
}
