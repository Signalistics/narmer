//! Embedded ROCm/HIP and CUDA kernel sources and launch geometry descriptors for `narmer`.
//!
//! Host engines (Tessera, Hipfire, TensorFold) can JIT-compile these sources directly via
//! `hiprtc` / `nvrtc` (matching their native kernel caches) or compile the `.hip` / `.cu`
//! files ahead of time.

use narmer_core::NarmerConfig;

#[cfg(any(feature = "rocm", feature = "cuda"))]
pub mod backend;

#[cfg(feature = "rocm")]
pub mod hip;

#[cfg(feature = "cuda")]
pub mod cuda;

pub mod zero_copy;
pub use zero_copy::{
    AnyZeroCopyField, AsKvCacheView, GpuDeviceKind, KvCacheView, MAX_ZERO_COPY_WELLS,
    ZeroCopyError, ZeroCopyField, ZeroCopyStep,
};

/// Shared HIP/CUDA device header containing all four Tier 1 field kernels.
pub const NARMER_COMMON_H: &str = include_str!("../../../kernels/narmer_common.h");

/// ROCm/HIP entry wrapper (`gfx11` / `gfx12` RDNA4 wave32 DPP-friendly).
pub const NARMER_HIP_SRC: &str = include_str!("../../../kernels/narmer_field.hip");

/// CUDA entry wrapper (`sm_80` .. `sm_121`).
pub const NARMER_CUDA_SRC: &str = include_str!("../../../kernels/narmer_field.cu");

/// Kernel names exported by `NARMER_COMMON_H`.
pub mod kernel_names {
    pub const INV_ROPE_BRIDGE: &str = "nm_inv_rope_bridge";
    pub const INV_ROPE_BRIDGE_BATCHED: &str = "nm_inv_rope_bridge_batched";
    pub const PAIRWISE_MERGE_COST_ROWS: &str = "nm_pairwise_merge_cost_rows";
    pub const MERGE_PAIR_IN_PLACE: &str = "nm_merge_pair_in_place";
    pub const MATERIALIZE_FRAME_ROPE: &str = "nm_materialize_frame_rope";
    pub const MATERIALIZE_FRAME_ROPE_BATCHED: &str = "nm_materialize_frame_rope_batched";
    pub const INIT_SIM_TILED64_BATCHED: &str = "nm_init_sim_tiled64_batched";
    pub const MERGE_LOOP_FUSED: &str = "nm_merge_loop_fused";
    pub const DENSE_SCORE_BATCH: &str = "nm_dense_score_batch";
    pub const INGEST_KV_CACHE_BATCHED: &str = "nm_ingest_kv_cache_batched";
    pub const MATERIALIZE_WELLS_TO_KV_CACHE_BATCHED: &str =
        "nm_materialize_wells_to_kv_cache_batched";
    pub const SHIFT_KV_CACHE_BATCHED: &str = "nm_shift_kv_cache_batched";
    pub const REPACK_WELLS_BATCHED: &str = "nm_repack_wells_batched";
}

/// Element data type of an engine's GPU-resident KV cache tensor.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDtype {
    F32 = 0,
    Bf16 = 1,
    F16 = 2,
}

impl KvDtype {
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
        }
    }
}

/// Stride and dtype description of a per-layer engine KV cache tensor on GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvCacheLayout {
    /// Stride in elements between consecutive token slots (`slot + 1`).
    pub slot_stride: u64,
    /// Stride in elements between consecutive KV heads (`kv_head + 1`).
    pub head_stride: u64,
    /// Element storage dtype in the engine KV cache (`F32`, `Bf16`, or `F16`).
    pub dtype: KvDtype,
}

impl KvCacheLayout {
    /// Standard interleaved layout `[max_slots, num_kv_heads, head_dim]` (Hipfire, Tessera, llama.cpp).
    pub const fn interleaved(num_kv_heads: usize, head_dim: usize, dtype: KvDtype) -> Self {
        Self {
            slot_stride: (num_kv_heads * head_dim) as u64,
            head_stride: head_dim as u64,
            dtype,
        }
    }

    /// Head-major planar layout `[num_kv_heads, max_slots, head_dim]` (vLLM, FlashAttention).
    pub const fn head_major(max_slots: usize, head_dim: usize, dtype: KvDtype) -> Self {
        Self {
            slot_stride: head_dim as u64,
            head_stride: (max_slots * head_dim) as u64,
            dtype,
        }
    }
}

/// Device launch grid dimensions `(grid_x, block_x)` for each Tier 1 GPU op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchGrid {
    pub grid_x: u32,
    pub block_x: u32,
}

/// Computes recommended GPU thread-block sizing for a given `head_dim`.
pub fn block_threads_for_head_dim(head_dim: usize) -> u32 {
    if head_dim >= 256 {
        256
    } else if head_dim >= 128 {
        128
    } else {
        64
    }
}

/// Launch grid for `nm_inv_rope_bridge` over `batch_count` flushed bridge tokens.
pub fn grid_inv_rope_bridge(cfg: &NarmerConfig, batch_count: usize) -> LaunchGrid {
    LaunchGrid {
        grid_x: batch_count as u32,
        block_x: block_threads_for_head_dim(cfg.head_dim),
    }
}

/// Launch grid for `nm_pairwise_merge_cost_rows` over `n_wells` wells.
pub fn grid_pairwise_merge_cost(n_wells: usize) -> LaunchGrid {
    LaunchGrid {
        grid_x: n_wells as u32,
        block_x: 256,
    }
}

/// Launch grid for `nm_materialize_frame_rope` over `n_slots` frame entries.
pub fn grid_materialize_frame(cfg: &NarmerConfig, n_slots: usize) -> LaunchGrid {
    LaunchGrid {
        grid_x: n_slots as u32,
        block_x: block_threads_for_head_dim(cfg.head_dim),
    }
}

/// Device merge parameters matching `struct NmMergeParams` in `narmer_common.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NmMergeParams {
    pub lambda_mass: f32,
    pub lambda_read: f32,
    pub lambda_topic: f32,
    pub lambda_focus: f32,
    pub sharpness_mass_ratio: f32,
    pub focus_topic: i32,
}

impl NmMergeParams {
    pub fn from_config(cfg: &NarmerConfig, focus_topic: Option<u16>) -> Self {
        Self {
            lambda_mass: cfg.lambda_mass,
            lambda_read: cfg.lambda_read,
            lambda_topic: cfg.lambda_topic,
            lambda_focus: cfg.lambda_focus,
            sharpness_mass_ratio: cfg.sharpness_mass_ratio,
            focus_topic: focus_topic.map_or(-1, i32::from),
        }
    }
}
