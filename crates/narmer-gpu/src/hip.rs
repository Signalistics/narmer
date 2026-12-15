//! Safe ROCm/HIP GPU runtime bindings for `narmer` Tier 1 kernels (`--features rocm`).

use std::ffi::c_void;
use std::ptr;

use narmer_core::NarmerConfig;

use crate::NmMergeParams;
pub use crate::backend::{GpuBackend, GpuBuf, GpuDenseScorer, GpuFieldCompactor, NmPairResult};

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
