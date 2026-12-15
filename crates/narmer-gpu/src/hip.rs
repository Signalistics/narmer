//! Safe ROCm/HIP GPU runtime bindings for `narmer` Tier 1 kernels (`--features rocm`).

use std::ffi::c_void;
use std::io;
use std::ptr;

use narmer_core::{DenseScorer, NarmerConfig, SemanticField};

use crate::NmMergeParams;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NmPairResult {
    pub cost: f32,
    pub i: u32,
    pub j: u32,
}

const HIP_MEMCPY_HOST_TO_DEVICE: i32 = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: i32 = 2;
const MAX_FUSED_WELLS: usize = 1024;

unsafe extern "C" {
    fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
    fn hipFree(ptr: *mut c_void) -> i32;
    fn hipMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: i32) -> i32;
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

/// Owned GPU buffer allocated via `hipMalloc`.
pub struct HipBuf<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> HipBuf<T> {
    pub fn alloc(len: usize) -> Result<Self, i32> {
        let mut raw: *mut c_void = ptr::null_mut();
        let bytes = (len.max(1)) * std::mem::size_of::<T>();
        let rc = unsafe { hipMalloc(&mut raw, bytes) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
        })
    }

    pub fn from_slice(src: &[T]) -> Result<Self, i32> {
        let mut buf = Self::alloc(src.len())?;
        buf.upload(src)?;
        Ok(buf)
    }

    pub fn upload(&mut self, src: &[T]) -> Result<(), i32> {
        self.upload_at(0, src)
    }

    pub fn upload_at(&mut self, offset: usize, src: &[T]) -> Result<(), i32> {
        assert!(offset + src.len() <= self.len);
        if src.is_empty() {
            return Ok(());
        }
        let bytes = std::mem::size_of_val(src);
        let rc = unsafe {
            hipMemcpy(
                self.ptr.add(offset).cast::<c_void>(),
                src.as_ptr().cast::<c_void>(),
                bytes,
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if rc != 0 { Err(rc) } else { Ok(()) }
    }

    pub fn download(&self, dst: &mut [T]) -> Result<(), i32> {
        assert!(dst.len() <= self.len);
        if dst.is_empty() {
            return Ok(());
        }
        let bytes = std::mem::size_of_val(dst);
        let rc = unsafe {
            hipMemcpy(
                dst.as_mut_ptr().cast::<c_void>(),
                self.ptr.cast::<c_void>(),
                bytes,
                HIP_MEMCPY_DEVICE_TO_HOST,
            )
        };
        if rc != 0 { Err(rc) } else { Ok(()) }
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }
}

impl<T> Drop for HipBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = hipFree(self.ptr.cast::<c_void>());
            }
        }
    }
}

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

/// Reusable ROCm/HIP workspace for batched multi-head `SemanticField` compaction on GPU.
///
/// Preallocates device and host staging buffers once and executes all global attention
/// heads concurrently via `nm_merge_loop_fused` (splitting automatically into rounds
/// whenever `n_wells > 1024`).
pub struct HipFieldCompactor {
    num_heads: usize,
    head_dim: usize,
    cap_wells: usize,
    d_k: HipBuf<f32>,
    d_v: HipBuf<f32>,
    d_kn: HipBuf<f32>,
    d_m: HipBuf<f32>,
    d_tp: HipBuf<f64>,
    d_r: HipBuf<f32>,
    d_t: HipBuf<u16>,
    d_rb: HipBuf<NmPairResult>,
    d_gb: HipBuf<NmPairResult>,
    h_k: Vec<f32>,
    h_v: Vec<f32>,
    h_kn: Vec<f32>,
    h_m: Vec<f32>,
    h_tp: Vec<f64>,
    h_r: Vec<f32>,
    h_t: Vec<u16>,
}

// SAFETY: `HipFieldCompactor` owns its device allocations exclusively and only accesses
// them under `&mut self`.
unsafe impl Send for HipFieldCompactor {}

impl HipFieldCompactor {
    pub fn new(num_heads: usize, max_wells: usize, head_dim: usize) -> Result<Self, i32> {
        let cap_wells = max_wells.clamp(1, MAX_FUSED_WELLS);
        let total = num_heads * cap_wells;
        let vec_len = total * head_dim;
        Ok(Self {
            num_heads,
            head_dim,
            cap_wells,
            d_k: HipBuf::alloc(vec_len)?,
            d_v: HipBuf::alloc(vec_len)?,
            d_kn: HipBuf::alloc(total)?,
            d_m: HipBuf::alloc(total)?,
            d_tp: HipBuf::alloc(total)?,
            d_r: HipBuf::alloc(total)?,
            d_t: HipBuf::alloc(total)?,
            d_rb: HipBuf::alloc(total)?,
            d_gb: HipBuf::alloc(num_heads.max(1))?,
            h_k: vec![0.0_f32; vec_len],
            h_v: vec![0.0_f32; vec_len],
            h_kn: vec![0.0_f32; total],
            h_m: vec![0.0_f32; total],
            h_tp: vec![0.0_f64; total],
            h_r: vec![0.0_f32; total],
            h_t: vec![0_u16; total],
        })
    }

    fn ensure_capacity(
        &mut self,
        num_heads: usize,
        wells_needed: usize,
        head_dim: usize,
    ) -> Result<(), i32> {
        let want = wells_needed.clamp(1, MAX_FUSED_WELLS);
        if num_heads == self.num_heads && head_dim == self.head_dim && want <= self.cap_wells {
            return Ok(());
        }
        let fresh = Self::new(num_heads, want, head_dim)?;
        *self = fresh;
        Ok(())
    }

    /// Drains pending bridges in `field` and compacts all heads to `cfg.gist_cap` on ROCm GPU.
    /// Returns the total number of pairwise merges executed across all heads.
    pub fn compact_field(&mut self, field: &mut SemanticField) -> Result<u64, i32> {
        field.drain_bridges_unmerged();
        let cfg = field.config().clone();
        let target_cap = cfg.gist_cap;
        let num_heads = field.heads().len();
        if num_heads == 0 {
            return Ok(0);
        }
        let n0 = field.heads()[0].gist_len();
        if n0 <= target_cap && field.heads().iter().all(|h| h.gist_len() <= target_cap) {
            return Ok(0);
        }

        let uniform = field.heads().iter().all(|h| h.gist_len() == n0);
        let d = cfg.head_dim;
        if uniform && n0 > target_cap {
            let mut total_merges = 0u64;
            let focus = field.heads()[0].active_focus_topic();
            let max_chunk = MAX_FUSED_WELLS.saturating_sub(target_cap).max(1);

            let mut cursor = target_cap;
            let mut cur_k: Vec<Vec<f32>> = (0..num_heads)
                .map(|h| {
                    let mut v = Vec::with_capacity(target_cap * d);
                    for w in field.heads()[h].wells().iter().take(target_cap) {
                        v.extend_from_slice(&w.k_pre);
                    }
                    v
                })
                .collect();
            let mut cur_v: Vec<Vec<f32>> = (0..num_heads)
                .map(|h| {
                    let mut v = Vec::with_capacity(target_cap * d);
                    for w in field.heads()[h].wells().iter().take(target_cap) {
                        v.extend_from_slice(&w.v);
                    }
                    v
                })
                .collect();
            let mut cur_kn: Vec<Vec<f32>> = (0..num_heads)
                .map(|h| {
                    field.heads()[h]
                        .wells()
                        .iter()
                        .take(target_cap)
                        .map(|w| w.k_norm)
                        .collect()
                })
                .collect();
            let mut cur_m: Vec<Vec<f32>> = (0..num_heads)
                .map(|h| {
                    field.heads()[h]
                        .wells()
                        .iter()
                        .take(target_cap)
                        .map(|w| w.mass)
                        .collect()
                })
                .collect();
            let mut cur_tp: Vec<Vec<f64>> = (0..num_heads)
                .map(|h| {
                    field.heads()[h]
                        .wells()
                        .iter()
                        .take(target_cap)
                        .map(|w| w.pos)
                        .collect()
                })
                .collect();
            let mut cur_r: Vec<Vec<f32>> = (0..num_heads)
                .map(|h| {
                    field.heads()[h]
                        .wells()
                        .iter()
                        .take(target_cap)
                        .map(|w| w.read_ema)
                        .collect()
                })
                .collect();
            let mut cur_t: Vec<Vec<u16>> = (0..num_heads)
                .map(|h| {
                    field.heads()[h]
                        .wells()
                        .iter()
                        .take(target_cap)
                        .map(|w| w.topic_id)
                        .collect()
                })
                .collect();

            while cursor < n0 {
                let take = (n0 - cursor).min(max_chunk);
                let n_round = target_cap + take;
                self.ensure_capacity(num_heads, n_round, d)?;

                let round_total = num_heads * n_round;
                let round_vec = round_total * d;
                for h in 0..num_heads {
                    let dst_base = h * n_round;
                    let dst_vec_base = dst_base * d;
                    self.h_k[dst_vec_base..dst_vec_base + target_cap * d]
                        .copy_from_slice(&cur_k[h]);
                    self.h_v[dst_vec_base..dst_vec_base + target_cap * d]
                        .copy_from_slice(&cur_v[h]);
                    self.h_kn[dst_base..dst_base + target_cap].copy_from_slice(&cur_kn[h]);
                    self.h_m[dst_base..dst_base + target_cap].copy_from_slice(&cur_m[h]);
                    self.h_tp[dst_base..dst_base + target_cap].copy_from_slice(&cur_tp[h]);
                    self.h_r[dst_base..dst_base + target_cap].copy_from_slice(&cur_r[h]);
                    self.h_t[dst_base..dst_base + target_cap].copy_from_slice(&cur_t[h]);

                    let wells = field.heads()[h].wells();
                    for j in 0..take {
                        let w = &wells[cursor + j];
                        let slot = dst_base + target_cap + j;
                        let voff = slot * d;
                        self.h_k[voff..voff + d].copy_from_slice(&w.k_pre);
                        self.h_v[voff..voff + d].copy_from_slice(&w.v);
                        self.h_kn[slot] = w.k_norm;
                        self.h_m[slot] = w.mass;
                        self.h_tp[slot] = w.pos;
                        self.h_r[slot] = w.read_ema;
                        self.h_t[slot] = w.topic_id;
                    }
                }

                self.d_k.upload(&self.h_k[..round_vec])?;
                self.d_v.upload(&self.h_v[..round_vec])?;
                self.d_kn.upload(&self.h_kn[..round_total])?;
                self.d_m.upload(&self.h_m[..round_total])?;
                self.d_tp.upload(&self.h_tp[..round_total])?;
                self.d_r.upload(&self.h_r[..round_total])?;
                self.d_t.upload(&self.h_t[..round_total])?;

                launch_merge_to_budget_batched(
                    &mut self.d_k,
                    &mut self.d_v,
                    &mut self.d_kn,
                    &mut self.d_m,
                    &mut self.d_tp,
                    &mut self.d_r,
                    &mut self.d_t,
                    &mut self.d_rb,
                    &mut self.d_gb,
                    num_heads,
                    n_round,
                    target_cap,
                    &cfg,
                    focus,
                )?;

                self.d_k.download(&mut self.h_k[..round_vec])?;
                self.d_v.download(&mut self.h_v[..round_vec])?;
                self.d_kn.download(&mut self.h_kn[..round_total])?;
                self.d_m.download(&mut self.h_m[..round_total])?;
                self.d_tp.download(&mut self.h_tp[..round_total])?;
                self.d_r.download(&mut self.h_r[..round_total])?;
                self.d_t.download(&mut self.h_t[..round_total])?;

                for h in 0..num_heads {
                    let src_base = h * n_round;
                    let src_vec_base = src_base * d;
                    cur_k[h]
                        .copy_from_slice(&self.h_k[src_vec_base..src_vec_base + target_cap * d]);
                    cur_v[h]
                        .copy_from_slice(&self.h_v[src_vec_base..src_vec_base + target_cap * d]);
                    cur_kn[h].copy_from_slice(&self.h_kn[src_base..src_base + target_cap]);
                    cur_m[h].copy_from_slice(&self.h_m[src_base..src_base + target_cap]);
                    cur_tp[h].copy_from_slice(&self.h_tp[src_base..src_base + target_cap]);
                    cur_r[h].copy_from_slice(&self.h_r[src_base..src_base + target_cap]);
                    cur_t[h].copy_from_slice(&self.h_t[src_base..src_base + target_cap]);
                }

                total_merges += (take as u64) * (num_heads as u64);
                cursor += take;
            }

            let per_head_merges = (n0 - target_cap) as u64;
            for (h, head) in field.heads_mut().iter_mut().enumerate() {
                head.apply_external_merge(
                    target_cap,
                    &cur_k[h],
                    &cur_v[h],
                    &cur_kn[h],
                    &cur_m[h],
                    &cur_tp[h],
                    &cur_r[h],
                    &cur_t[h],
                    per_head_merges,
                );
            }
            return Ok(total_merges);
        }

        field.flush_bridges();
        Ok(0)
    }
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

/// GPU VRAM-resident orbital dense similarity scorer (`Q @ D^T`) over ROCm/HIP.
///
/// Keeps unit-normalized document embeddings resident in VRAM with incremental per-doc H2D
/// uploads and computes batched multi-query similarity matrices in a single kernel launch.
pub struct HipDenseScorer {
    dim: usize,
    doc_cap: usize,
    doc_count: usize,
    host_docs: Vec<f32>,
    d_docs: Option<HipBuf<f32>>,
    d_queries: Option<HipBuf<f32>>,
    q_cap: usize,
    d_scores: Option<HipBuf<f32>>,
    score_cap: usize,
}

// HIP device allocations are owned exclusively by `HipDenseScorer` and safe to move across threads.
unsafe impl Send for HipDenseScorer {}

impl HipDenseScorer {
    /// Creates a new GPU-resident dense scorer for `dim`-dimensional unit embeddings.
    pub fn new(dim: usize) -> io::Result<Self> {
        if dim == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "embedding dim must be > 0",
            ));
        }
        Ok(Self {
            dim,
            doc_cap: 0,
            doc_count: 0,
            host_docs: Vec::new(),
            d_docs: None,
            d_queries: None,
            q_cap: 0,
            d_scores: None,
            score_cap: 0,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn doc_count(&self) -> usize {
        self.doc_count
    }

    fn hip_err(op: &str, rc: i32) -> io::Error {
        io::Error::other(format!("HIP {op} failed with error code {rc}"))
    }

    fn ensure_doc_capacity(&mut self, needed: usize) -> io::Result<()> {
        if needed <= self.doc_cap && self.d_docs.is_some() {
            return Ok(());
        }
        let new_cap = needed.next_power_of_two().max(64);
        let mut buf =
            HipBuf::<f32>::alloc(new_cap * self.dim).map_err(|e| Self::hip_err("hipMalloc", e))?;
        if !self.host_docs.is_empty() {
            buf.upload(&self.host_docs)
                .map_err(|e| Self::hip_err("hipMemcpy H2D", e))?;
        }
        self.d_docs = Some(buf);
        self.doc_cap = new_cap;
        Ok(())
    }
}

impl DenseScorer for HipDenseScorer {
    fn set_doc(&mut self, doc_id: usize, emb: &[f32]) -> io::Result<()> {
        if emb.len() != self.dim {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "embedding dim mismatch: got {}, expected {}",
                    emb.len(),
                    self.dim
                ),
            ));
        }
        let needed = doc_id + 1;
        if needed > self.doc_count {
            self.doc_count = needed;
            self.host_docs.resize(self.doc_count * self.dim, 0.0);
        }
        self.host_docs[doc_id * self.dim..(doc_id + 1) * self.dim].copy_from_slice(emb);

        let needs_realloc = needed > self.doc_cap || self.d_docs.is_none();
        self.ensure_doc_capacity(needed)?;
        if !needs_realloc {
            self.d_docs
                .as_mut()
                .expect("d_docs allocated")
                .upload_at(doc_id * self.dim, emb)
                .map_err(|e| Self::hip_err("hipMemcpy H2D", e))?;
        }
        Ok(())
    }

    fn score_batch(&mut self, queries: &[&[f32]], doc_count: usize) -> io::Result<Vec<f32>> {
        let n_docs = doc_count.min(self.doc_count);
        if queries.is_empty() || doc_count == 0 {
            return Ok(Vec::new());
        }
        if n_docs == 0 {
            return Ok(vec![0.0; queries.len() * doc_count]);
        }
        let mut q_flat = Vec::with_capacity(queries.len() * self.dim);
        for q in queries {
            if q.len() != self.dim {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("query dim mismatch: got {}, expected {}", q.len(), self.dim),
                ));
            }
            q_flat.extend_from_slice(q);
        }

        if queries.len() > self.q_cap || self.d_queries.is_none() {
            let cap = queries.len().next_power_of_two().max(8);
            self.d_queries = Some(
                HipBuf::<f32>::alloc(cap * self.dim).map_err(|e| Self::hip_err("hipMalloc", e))?,
            );
            self.q_cap = cap;
        }
        let score_elems = queries.len() * n_docs;
        if score_elems > self.score_cap || self.d_scores.is_none() {
            let cap = score_elems.next_power_of_two().max(256);
            self.d_scores =
                Some(HipBuf::<f32>::alloc(cap).map_err(|e| Self::hip_err("hipMalloc", e))?);
            self.score_cap = cap;
        }

        let d_q = self.d_queries.as_mut().expect("d_queries allocated");
        d_q.upload(&q_flat)
            .map_err(|e| Self::hip_err("hipMemcpy H2D", e))?;
        let d_docs = self.d_docs.as_ref().expect("d_docs allocated");
        let d_scores = self.d_scores.as_mut().expect("d_scores allocated");
        launch_dense_score_batch(d_q, d_docs, d_scores, queries.len(), n_docs, self.dim)
            .map_err(|e| Self::hip_err("nm_dense_score_batch", e))?;

        let mut raw = vec![0.0_f32; score_elems];
        d_scores
            .download(&mut raw)
            .map_err(|e| Self::hip_err("hipMemcpy D2H", e))?;

        if n_docs == doc_count {
            return Ok(raw);
        }
        let mut padded = vec![0.0_f32; queries.len() * doc_count];
        for qi in 0..queries.len() {
            padded[qi * doc_count..qi * doc_count + n_docs]
                .copy_from_slice(&raw[qi * n_docs..(qi + 1) * n_docs]);
        }
        Ok(padded)
    }
}
