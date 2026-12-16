//! Backend-agnostic zero-copy GPU-to-GPU adaptor for `narmer-gpu`.
//!
//! Engines can talk to [`ZeroCopyField`] (or concrete [`AnyZeroCopyField`]) using plain raw
//! device pointers (`*mut c_void` / `*mut f32`), [`KvCacheView`], and [`ZeroCopyStep`] without
//! importing HIP- or CUDA-specific types or writing `#[cfg(feature = "...")]` branches at call sites.

use std::ffi::c_void;
use std::fmt;

use narmer_core::NarmerConfig;

use crate::KvCacheLayout;

/// Selects which GPU backend [`AnyZeroCopyField::new`] should instantiate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GpuDeviceKind {
    /// Picks the compiled backend automatically (prefers ROCm if both `rocm` and `cuda` are enabled).
    #[default]
    Auto,
    /// Explicitly selects the ROCm/HIP backend (`--features rocm`).
    Rocm,
    /// Explicitly selects the CUDA backend (`--features cuda`).
    Cuda,
}

/// Maximum per-head well capacity supported by the fused GPU Tier-1 compaction kernel.
pub const MAX_ZERO_COPY_WELLS: usize = 1024;

/// Error returned when creating or executing a [`ZeroCopyField`] operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZeroCopyError {
    /// Requested GPU backend was not compiled into `narmer-gpu`.
    BackendUnavailable(GpuDeviceKind),
    /// Configuration violates a hard GPU kernel capacity invariant.
    InvalidConfig(&'static str),
    /// Native HIP or CUDA runtime returned a non-zero error code.
    RuntimeCode { backend: &'static str, code: i32 },
}

impl fmt::Display for ZeroCopyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BackendUnavailable(kind) => write!(
                f,
                "narmer-gpu backend {kind:?} is not enabled (compile with --features rocm or --features cuda)"
            ),
            Self::InvalidConfig(msg) => write!(f, "invalid narmer-gpu configuration: {msg}"),
            Self::RuntimeCode { backend, code } => {
                write!(f, "{backend} runtime error code {code}")
            }
        }
    }
}

impl std::error::Error for ZeroCopyError {}

/// Engine-agnostic non-owning view over a model's per-layer GPU KV cache buffers.
#[derive(Clone, Copy, Debug)]
pub struct KvCacheView<'a> {
    /// Per-global-layer device pointers to K cache tensors (`len == cfg.num_global_layers`).
    pub layer_k_ptrs: &'a [*mut c_void],
    /// Per-global-layer device pointers to V cache tensors (`len == cfg.num_global_layers`).
    pub layer_v_ptrs: &'a [*mut c_void],
    /// Memory stride and element dtype (`F32`, `Bf16`, or `F16`).
    pub layout: KvCacheLayout,
    /// Optional device pointer for per-slot attention bias `[num_heads, attn_bias_stride]`.
    pub attn_bias_ptr: *mut f32,
    /// Per-head slot stride of `attn_bias_ptr` (ignored when `attn_bias_ptr` is null).
    pub attn_bias_stride: usize,
}

impl<'a> KvCacheView<'a> {
    /// Creates a view over per-layer K and V device pointers with no attention-bias output buffer.
    pub const fn new(
        layer_k_ptrs: &'a [*mut c_void],
        layer_v_ptrs: &'a [*mut c_void],
        layout: KvCacheLayout,
    ) -> Self {
        Self {
            layer_k_ptrs,
            layer_v_ptrs,
            layout,
            attn_bias_ptr: std::ptr::null_mut(),
            attn_bias_stride: 0,
        }
    }

    /// Attaches an engine-owned device buffer `[num_heads, stride]` to receive bounded log-mass
    /// attention bias (`min(alpha * ln(M), mass_bias_max)`) during gist materialization.
    pub const fn with_attn_bias(mut self, ptr: *mut f32, stride: usize) -> Self {
        self.attn_bias_ptr = ptr;
        self.attn_bias_stride = stride;
        self
    }

    #[cfg(any(feature = "rocm", feature = "cuda"))]
    #[inline]
    pub(crate) fn attn_bias_raw(&self) -> Option<(*mut f32, usize)> {
        if self.attn_bias_ptr.is_null() {
            None
        } else {
            Some((self.attn_bias_ptr, self.attn_bias_stride))
        }
    }
}

/// Optional helper trait an engine can implement once on its own KV cache container so call sites
/// can pass `&engine_kv` directly to [`ZeroCopyField`] adapters.
pub trait AsKvCacheView {
    fn as_kv_cache_view(&self) -> KvCacheView<'_>;
}

impl AsKvCacheView for KvCacheView<'_> {
    fn as_kv_cache_view(&self) -> KvCacheView<'_> {
        *self
    }
}

/// Parameters for a single full zero-copy compaction cycle (`ingest -> compact -> shift -> materialize`).
#[derive(Clone, Copy, Debug)]
pub struct ZeroCopyStep {
    /// First slot in the engine KV cache to evict/absorb into VRAM wells.
    pub evict_slot_start: usize,
    /// Number of consecutive tokens to absorb from `evict_slot_start`.
    pub evict_count: usize,
    /// RoPE position currently baked into `evict_slot_start` (incrementing by `+1.0` per token).
    pub evict_stored_pos_start: f32,
    /// True chronological token index of `evict_slot_start`.
    pub evict_true_pos_start: u64,
    /// Destination slot in the engine KV cache where compacted gist wells are written.
    pub gist_dst_slot: usize,
    /// Target dense RoPE position of `gist_dst_slot` (incrementing by `+1.0` per gist well).
    pub gist_dst_pos_start: f32,
    /// Current first slot of the exact recent `[window]` in the engine KV cache.
    pub window_src_slot: usize,
    /// New first slot of the exact recent `[window]` after compaction.
    pub window_dst_slot: usize,
    /// Number of exact tokens in `[window]`.
    pub window_count: usize,
    /// Composed RoPE shift `new_window_pos - old_window_pos` applied to shifted window keys.
    pub window_delta_pos: f32,
    /// Optional active topic ID protected during merge cost evaluation.
    pub focus_topic: Option<u16>,
}

/// Object-safe, backend-agnostic interface for 100% zero-copy GPU-to-GPU Tier 1 KV management.
///
/// Implemented by both `HipZeroCopyField` (`--features rocm`) and `CudaZeroCopyField`
/// (`--features cuda`), as well as the concrete [`AnyZeroCopyField`] enum adaptor.
pub trait ZeroCopyField {
    /// Human-readable backend identifier (`"HIP"` or `"CUDA"`).
    fn backend_name(&self) -> &'static str;

    /// Number of active wells currently held in VRAM per head.
    fn num_wells(&self) -> usize;

    /// Maximum well capacity per head (`gist_cap + bridge_cap`).
    fn max_wells(&self) -> usize;

    /// Current per-head well row stride in VRAM.
    fn well_stride(&self) -> usize;

    /// Cumulative pairwise merges executed in VRAM across all heads.
    fn total_merges(&self) -> u64;

    /// Resets active well count to zero while keeping VRAM buffers allocated.
    fn reset(&mut self);

    /// Returns the immutable configuration this field was created with.
    fn config(&self) -> &NarmerConfig;

    /// Synchronizes the active GPU device.
    fn device_synchronize(&self) -> Result<(), ZeroCopyError>;

    /// Zero-copy ingest of `count` slots from `kv` into VRAM wells on `stream`.
    ///
    /// # Safety
    /// All device pointers in `kv` and `stream` must be valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    unsafe fn ingest_on_stream(
        &mut self,
        kv: &KvCacheView<'_>,
        src_slot_start: usize,
        count: usize,
        stored_pos_start: f32,
        stored_pos_arr: Option<&[f32]>,
        true_pos_start: u64,
        stream: *mut c_void,
    ) -> Result<usize, ZeroCopyError>;

    /// Compacts VRAM wells down to `cfg.gist_cap` in-place on `stream`.
    ///
    /// # Safety
    /// `stream` must be null (default stream) or a valid GPU stream handle.
    unsafe fn compact_on_stream(
        &mut self,
        focus_topic: Option<u16>,
        stream: *mut c_void,
    ) -> Result<u64, ZeroCopyError>;

    /// Materializes VRAM gist wells directly into `kv` at `dst_slot_start` on `stream`.
    ///
    /// # Safety
    /// All device pointers in `kv` and `stream` must be valid until `stream` completes.
    unsafe fn materialize_gist_on_stream(
        &mut self,
        kv: &KvCacheView<'_>,
        dst_slot_start: usize,
        dst_pos_start: f32,
        delta_pos: Option<&[f32]>,
        stream: *mut c_void,
    ) -> Result<(), ZeroCopyError>;

    /// Shifts `count` exact tokens from `src_slot_start` to `dst_slot_start` inside `kv` with
    /// composed RoPE `R(delta_pos)` on `stream` (automatically overlap-safe).
    ///
    /// # Safety
    /// All device pointers in `kv` and `stream` must be valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    unsafe fn shift_window_on_stream(
        &mut self,
        kv: &KvCacheView<'_>,
        src_slot_start: usize,
        dst_slot_start: usize,
        count: usize,
        delta_pos: f32,
        stream: *mut c_void,
    ) -> Result<(), ZeroCopyError>;

    /// Executes a complete zero-copy cycle (`ingest -> compact -> shift_window -> materialize_gist`)
    /// asynchronously on `stream`. Returns `(merges_queued, active_gist_wells)`.
    ///
    /// # Safety
    /// All device pointers in `kv` and `stream` must be valid until `stream` completes.
    unsafe fn step_on_stream(
        &mut self,
        kv: &KvCacheView<'_>,
        step: &ZeroCopyStep,
        stream: *mut c_void,
    ) -> Result<(u64, usize), ZeroCopyError>;
}

/// Concrete backend-agnostic adaptor wrapping whichever zero-copy GPU backend (`ROCm/HIP` and/or
/// `CUDA`) is enabled at compile time.
///
/// Gives engines a single concrete Rust type with static dispatch and zero `#[cfg]` branching.
pub enum AnyZeroCopyField {
    #[cfg(feature = "rocm")]
    Rocm(crate::hip::HipZeroCopyField),
    #[cfg(feature = "cuda")]
    Cuda(crate::cuda::CudaZeroCopyField),
}

impl AnyZeroCopyField {
    /// Validates a [`NarmerConfig`] against zero-copy GPU kernel capacity invariants.
    pub fn validate_config(cfg: &NarmerConfig) -> Result<(), ZeroCopyError> {
        if cfg.mode.uses_gist_field() && cfg.gist_cap >= MAX_ZERO_COPY_WELLS {
            return Err(ZeroCopyError::InvalidConfig(
                "gist_cap must be strictly less than MAX_ZERO_COPY_WELLS (1024) so evicted tokens have room to ingest",
            ));
        }
        Ok(())
    }

    /// Creates a zero-copy GPU field for the requested [`GpuDeviceKind`] (or [`GpuDeviceKind::Auto`]).
    #[allow(unused_variables)]
    pub fn new(cfg: NarmerConfig, kind: GpuDeviceKind) -> Result<Self, ZeroCopyError> {
        Self::validate_config(&cfg)?;
        match kind {
            GpuDeviceKind::Auto => {
                #[cfg(feature = "rocm")]
                {
                    crate::hip::HipZeroCopyField::new(cfg)
                        .map(Self::Rocm)
                        .map_err(|code| ZeroCopyError::RuntimeCode {
                            backend: "HIP",
                            code,
                        })
                }
                #[cfg(all(feature = "cuda", not(feature = "rocm")))]
                {
                    crate::cuda::CudaZeroCopyField::new(cfg)
                        .map(Self::Cuda)
                        .map_err(|code| ZeroCopyError::RuntimeCode {
                            backend: "CUDA",
                            code,
                        })
                }
                #[cfg(not(any(feature = "rocm", feature = "cuda")))]
                {
                    Err(ZeroCopyError::BackendUnavailable(GpuDeviceKind::Auto))
                }
            }
            GpuDeviceKind::Rocm => {
                #[cfg(feature = "rocm")]
                {
                    crate::hip::HipZeroCopyField::new(cfg)
                        .map(Self::Rocm)
                        .map_err(|code| ZeroCopyError::RuntimeCode {
                            backend: "HIP",
                            code,
                        })
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(ZeroCopyError::BackendUnavailable(GpuDeviceKind::Rocm))
                }
            }
            GpuDeviceKind::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    crate::cuda::CudaZeroCopyField::new(cfg)
                        .map(Self::Cuda)
                        .map_err(|code| ZeroCopyError::RuntimeCode {
                            backend: "CUDA",
                            code,
                        })
                }
                #[cfg(not(feature = "cuda"))]
                {
                    Err(ZeroCopyError::BackendUnavailable(GpuDeviceKind::Cuda))
                }
            }
        }
    }

    /// Convenience factory returning a boxed trait object `Box<dyn ZeroCopyField>`.
    pub fn new_boxed(
        cfg: NarmerConfig,
        kind: GpuDeviceKind,
    ) -> Result<Box<dyn ZeroCopyField>, ZeroCopyError> {
        Ok(Box::new(Self::new(cfg, kind)?))
    }

    /// Returns `true` if `kind` is compiled into this build of `narmer-gpu`.
    pub const fn is_available(kind: GpuDeviceKind) -> bool {
        match kind {
            GpuDeviceKind::Auto => cfg!(any(feature = "rocm", feature = "cuda")),
            GpuDeviceKind::Rocm => cfg!(feature = "rocm"),
            GpuDeviceKind::Cuda => cfg!(feature = "cuda"),
        }
    }
}

macro_rules! dispatch_any {
    ($self:expr, $inner:ident => $body:expr) => {
        match $self {
            #[cfg(feature = "rocm")]
            AnyZeroCopyField::Rocm($inner) => $body,
            #[cfg(feature = "cuda")]
            AnyZeroCopyField::Cuda($inner) => $body,
            #[cfg(not(any(feature = "rocm", feature = "cuda")))]
            _ => unreachable!("AnyZeroCopyField cannot be constructed without a GPU feature"),
        }
    };
}

#[cfg_attr(not(any(feature = "rocm", feature = "cuda")), allow(unused_variables))]
impl ZeroCopyField for AnyZeroCopyField {
    fn backend_name(&self) -> &'static str {
        dispatch_any!(self, f => f.backend_name())
    }

    fn num_wells(&self) -> usize {
        dispatch_any!(self, f => f.num_wells())
    }

    fn max_wells(&self) -> usize {
        dispatch_any!(self, f => f.max_wells())
    }

    fn well_stride(&self) -> usize {
        dispatch_any!(self, f => f.well_stride())
    }

    fn total_merges(&self) -> u64 {
        dispatch_any!(self, f => f.total_merges())
    }

    fn reset(&mut self) {
        dispatch_any!(self, f => f.reset())
    }

    fn config(&self) -> &NarmerConfig {
        dispatch_any!(self, f => f.config())
    }

    fn device_synchronize(&self) -> Result<(), ZeroCopyError> {
        dispatch_any!(self, f => f.device_synchronize())
    }

    unsafe fn ingest_on_stream(
        &mut self,
        kv: &KvCacheView<'_>,
        src_slot_start: usize,
        count: usize,
        stored_pos_start: f32,
        stored_pos_arr: Option<&[f32]>,
        true_pos_start: u64,
        stream: *mut c_void,
    ) -> Result<usize, ZeroCopyError> {
        dispatch_any!(self, f => unsafe {
            f.ingest_on_stream(
                kv,
                src_slot_start,
                count,
                stored_pos_start,
                stored_pos_arr,
                true_pos_start,
                stream,
            )
        })
    }

    unsafe fn compact_on_stream(
        &mut self,
        focus_topic: Option<u16>,
        stream: *mut c_void,
    ) -> Result<u64, ZeroCopyError> {
        dispatch_any!(self, f => unsafe { f.compact_on_stream(focus_topic, stream) })
    }

    unsafe fn materialize_gist_on_stream(
        &mut self,
        kv: &KvCacheView<'_>,
        dst_slot_start: usize,
        dst_pos_start: f32,
        delta_pos: Option<&[f32]>,
        stream: *mut c_void,
    ) -> Result<(), ZeroCopyError> {
        dispatch_any!(self, f => unsafe {
            f.materialize_gist_on_stream(kv, dst_slot_start, dst_pos_start, delta_pos, stream)
        })
    }

    unsafe fn shift_window_on_stream(
        &mut self,
        kv: &KvCacheView<'_>,
        src_slot_start: usize,
        dst_slot_start: usize,
        count: usize,
        delta_pos: f32,
        stream: *mut c_void,
    ) -> Result<(), ZeroCopyError> {
        dispatch_any!(self, f => unsafe {
            f.shift_window_on_stream(kv, src_slot_start, dst_slot_start, count, delta_pos, stream)
        })
    }

    unsafe fn step_on_stream(
        &mut self,
        kv: &KvCacheView<'_>,
        step: &ZeroCopyStep,
        stream: *mut c_void,
    ) -> Result<(u64, usize), ZeroCopyError> {
        dispatch_any!(self, f => unsafe { f.step_on_stream(kv, step, stream) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn any_zero_copy_field_reports_compile_time_availability() {
        let cfg = NarmerConfig::default();
        assert_eq!(
            AnyZeroCopyField::is_available(GpuDeviceKind::Rocm),
            cfg!(feature = "rocm")
        );
        assert_eq!(
            AnyZeroCopyField::is_available(GpuDeviceKind::Cuda),
            cfg!(feature = "cuda")
        );
        #[cfg(not(any(feature = "rocm", feature = "cuda")))]
        {
            assert_eq!(
                AnyZeroCopyField::new(cfg, GpuDeviceKind::Auto).err(),
                Some(ZeroCopyError::BackendUnavailable(GpuDeviceKind::Auto))
            );
        }
        #[cfg(any(feature = "rocm", feature = "cuda"))]
        {
            let boxed: Box<dyn ZeroCopyField> =
                AnyZeroCopyField::new_boxed(cfg, GpuDeviceKind::Auto).expect("auto GPU backend");
            assert!(boxed.backend_name() == "HIP" || boxed.backend_name() == "CUDA");
            assert_eq!(boxed.num_wells(), 0);
        }
    }

    #[test]
    fn validate_config_rejects_gist_cap_at_or_above_fused_limit() {
        let mut cfg = NarmerConfig {
            gist_cap: MAX_ZERO_COPY_WELLS - 1,
            ..NarmerConfig::default()
        };
        assert!(AnyZeroCopyField::validate_config(&cfg).is_ok());

        cfg.gist_cap = MAX_ZERO_COPY_WELLS;
        assert!(matches!(
            AnyZeroCopyField::validate_config(&cfg),
            Err(ZeroCopyError::InvalidConfig(_))
        ));

        // Streaming-only modes bypass the Tier-1 gist kernel so gist_cap is unused.
        cfg.mode = narmer_core::OperatingMode::StreamingAndOrbital;
        assert!(AnyZeroCopyField::validate_config(&cfg).is_ok());
    }
}
