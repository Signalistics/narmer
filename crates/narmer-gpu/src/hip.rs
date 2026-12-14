//! Safe ROCm/HIP GPU runtime bindings for `narmer` Tier 1 kernels (`--features rocm`).

use std::ffi::c_void;
use std::ptr;

use narmer_core::NarmerConfig;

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
        assert!(src.len() <= self.len);
        if src.is_empty() {
            return Ok(());
        }
        let bytes = src.len() * std::mem::size_of::<T>();
        let rc = unsafe {
            hipMemcpy(
                self.ptr.cast::<c_void>(),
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
        let bytes = dst.len() * std::mem::size_of::<T>();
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
            ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(rc);
    }
    let sync = unsafe { hipDeviceSynchronize() };
    if sync != 0 { Err(sync) } else { Ok(()) }
}

/// Runs `n_start -> target_cap` asynchronous merge steps entirely on GPU with zero host sync.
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
            ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(rc);
    }
    let sync = unsafe { hipDeviceSynchronize() };
    if sync != 0 { Err(sync) } else { Ok(()) }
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
            ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(rc);
    }
    let sync = unsafe { hipDeviceSynchronize() };
    if sync != 0 { Err(sync) } else { Ok(()) }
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
            ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(rc);
    }
    let sync = unsafe { hipDeviceSynchronize() };
    if sync != 0 { Err(sync) } else { Ok(()) }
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
            ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(rc);
    }
    let sync = unsafe { hipDeviceSynchronize() };
    if sync != 0 { Err(sync) } else { Ok(()) }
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
            ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(rc);
    }
    let sync = unsafe { hipDeviceSynchronize() };
    if sync != 0 { Err(sync) } else { Ok(()) }
}
