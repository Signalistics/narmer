//! Shared generic GPU buffer, field compactor, and dense orbital scorer backed by a thin
//! [`GpuBackend`] trait implemented by ROCm/HIP (`hip.rs`) and CUDA (`cuda.rs`).

use std::ffi::c_void;
use std::io;
use std::marker::PhantomData;
use std::ptr;

use narmer_core::{DenseScorer, NarmerConfig, RopeTable, SemanticField};

use crate::{KvCacheLayout, KvDtype, KvCacheView, ZeroCopyError, ZeroCopyField, ZeroCopyStep};

pub(crate) const MAX_FUSED_WELLS: usize = crate::MAX_ZERO_COPY_WELLS;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NmPairResult {
    pub cost: f32,
    pub i: u32,
    pub j: u32,
}

/// Low-level device runtime contract implemented by ROCm/HIP and CUDA backends.
pub trait GpuBackend: 'static {
    const NAME: &'static str;

    /// # Safety
    /// Calls the native GPU runtime allocator.
    unsafe fn malloc(ptr_out: *mut *mut c_void, bytes: usize) -> i32;
    /// # Safety
    /// `ptr` must be a valid device allocation returned by `malloc`.
    unsafe fn free(ptr: *mut c_void) -> i32;
    /// # Safety
    /// Calls the native page-locked host allocator (`hipHostMalloc` / `cudaMallocHost`).
    unsafe fn host_malloc(ptr_out: *mut *mut c_void, bytes: usize) -> i32;
    /// # Safety
    /// `ptr` must be a valid pinned host allocation returned by `host_malloc`.
    unsafe fn host_free(ptr: *mut c_void) -> i32;
    /// # Safety
    /// `dst` (device) and `src` (host) must be valid for `bytes`.
    unsafe fn memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    /// # Safety
    /// Asynchronous default-stream H2D copy; `src` must remain valid until device sync.
    unsafe fn memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    /// # Safety
    /// Asynchronous stream-specific H2D copy; `src` must remain valid until `stream` completes.
    unsafe fn memcpy_h2d_on_stream(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    /// # Safety
    /// Strided 2D host-to-device copy (`height` rows of `width` bytes).
    unsafe fn memcpy_h2d_2d(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
    ) -> i32;
    /// # Safety
    /// Asynchronous default-stream 2D H2D copy; `src` must remain valid until device sync.
    unsafe fn memcpy_h2d_2d_async(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
    ) -> i32;
    /// # Safety
    /// `dst` (host) and `src` (device) must be valid for `bytes`.
    unsafe fn memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    /// # Safety
    /// Asynchronous default-stream D2H copy; `dst` must remain valid until device sync.
    unsafe fn memcpy_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;

    fn device_synchronize() -> Result<(), i32>;

    /// # Safety
    /// Enqueues batched merge on the default stream without syncing; buffers must remain live until sync.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_merge_to_budget_batched_async(
        k_pre: &mut GpuBuf<Self, f32>,
        v: &mut GpuBuf<Self, f32>,
        k_norm: &mut GpuBuf<Self, f32>,
        mass: &mut GpuBuf<Self, f32>,
        true_pos: &mut GpuBuf<Self, f64>,
        read_ema: &mut GpuBuf<Self, f32>,
        topics: &mut GpuBuf<Self, u16>,
        row_best: &mut GpuBuf<Self, NmPairResult>,
        global_best: &mut GpuBuf<Self, NmPairResult>,
        num_heads: usize,
        n_wells: usize,
        target_cap: usize,
        cfg: &NarmerConfig,
        focus_topic: Option<u16>,
    ) -> Result<(), i32>
    where
        Self: Sized;

    #[allow(clippy::too_many_arguments)]
    fn launch_merge_to_budget_batched(
        k_pre: &mut GpuBuf<Self, f32>,
        v: &mut GpuBuf<Self, f32>,
        k_norm: &mut GpuBuf<Self, f32>,
        mass: &mut GpuBuf<Self, f32>,
        true_pos: &mut GpuBuf<Self, f64>,
        read_ema: &mut GpuBuf<Self, f32>,
        topics: &mut GpuBuf<Self, u16>,
        row_best: &mut GpuBuf<Self, NmPairResult>,
        global_best: &mut GpuBuf<Self, NmPairResult>,
        num_heads: usize,
        n_wells: usize,
        target_cap: usize,
        cfg: &NarmerConfig,
        focus_topic: Option<u16>,
    ) -> Result<(), i32>
    where
        Self: Sized;

    /// # Safety
    /// Enqueues batched merge on `stream` without syncing; buffers must remain live until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_merge_to_budget_batched_on_stream(
        k_pre: &mut GpuBuf<Self, f32>,
        v: &mut GpuBuf<Self, f32>,
        k_norm: &mut GpuBuf<Self, f32>,
        mass: &mut GpuBuf<Self, f32>,
        true_pos: &mut GpuBuf<Self, f64>,
        read_ema: &mut GpuBuf<Self, f32>,
        topics: &mut GpuBuf<Self, u16>,
        row_best: &mut GpuBuf<Self, NmPairResult>,
        global_best: &mut GpuBuf<Self, NmPairResult>,
        num_heads: usize,
        n_wells: usize,
        target_cap: usize,
        cfg: &NarmerConfig,
        focus_topic: Option<u16>,
        stream: *mut c_void,
    ) -> Result<(), i32>
    where
        Self: Sized;

    /// # Safety
    /// Enqueues zero-copy KV-cache ingest into VRAM wells on `stream`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_ingest_kv_cache_batched(
        layer_k_ptrs: *const *const c_void,
        layer_v_ptrs: *const *const c_void,
        stored_pos_arr: *const f32,
        inv_freq: &GpuBuf<Self, f32>,
        k_pre_wells: &mut GpuBuf<Self, f32>,
        v_wells: &mut GpuBuf<Self, f32>,
        k_norm_wells: &mut GpuBuf<Self, f32>,
        mass_wells: &mut GpuBuf<Self, f32>,
        true_pos_wells: &mut GpuBuf<Self, f64>,
        read_ema_wells: &mut GpuBuf<Self, f32>,
        topic_wells: &mut GpuBuf<Self, u16>,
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
    ) -> Result<(), i32>
    where
        Self: Sized;

    /// # Safety
    /// Enqueues zero-copy well materialization directly into engine KV cache device pointers on `stream`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_materialize_wells_to_kv_cache_batched(
        k_pre_wells: &GpuBuf<Self, f32>,
        v_wells: &GpuBuf<Self, f32>,
        mass_wells: &GpuBuf<Self, f32>,
        delta_pos: *const f32,
        inv_freq: &GpuBuf<Self, f32>,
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
    ) -> Result<(), i32>
    where
        Self: Sized;

    /// # Safety
    /// Enqueues zero-copy composed-RoPE KV cache shift between device pointer tables on `stream`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_shift_kv_cache_batched(
        src_k_ptrs: *const *const c_void,
        src_v_ptrs: *const *const c_void,
        dst_k_ptrs: *const *mut c_void,
        dst_v_ptrs: *const *mut c_void,
        inv_freq: &GpuBuf<Self, f32>,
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
    ) -> Result<(), i32>
    where
        Self: Sized;

    /// # Safety
    /// Enqueues VRAM well-stride repack on `stream`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_repack_wells_batched(
        src_k: &GpuBuf<Self, f32>,
        src_v: &GpuBuf<Self, f32>,
        src_kn: &GpuBuf<Self, f32>,
        src_m: &GpuBuf<Self, f32>,
        src_tp: &GpuBuf<Self, f64>,
        src_r: &GpuBuf<Self, f32>,
        src_t: &GpuBuf<Self, u16>,
        dst_k: &mut GpuBuf<Self, f32>,
        dst_v: &mut GpuBuf<Self, f32>,
        dst_kn: &mut GpuBuf<Self, f32>,
        dst_m: &mut GpuBuf<Self, f32>,
        dst_tp: &mut GpuBuf<Self, f64>,
        dst_r: &mut GpuBuf<Self, f32>,
        dst_t: &mut GpuBuf<Self, u16>,
        num_heads: usize,
        src_stride: usize,
        dst_stride: usize,
        count: usize,
        head_dim: usize,
        stream: *mut c_void,
    ) -> Result<(), i32>
    where
        Self: Sized;

    fn launch_dense_score_batch(
        queries: &GpuBuf<Self, f32>,
        docs: &GpuBuf<Self, f32>,
        scores_out: &mut GpuBuf<Self, f32>,
        num_queries: usize,
        num_docs: usize,
        dim: usize,
    ) -> Result<(), i32>
    where
        Self: Sized;
}

/// Owned GPU device buffer parameterized over [`GpuBackend`].
pub struct GpuBuf<B: GpuBackend, T> {
    ptr: *mut T,
    len: usize,
    _backend: PhantomData<B>,
}

impl<B: GpuBackend, T> GpuBuf<B, T> {
    pub fn alloc(len: usize) -> Result<Self, i32> {
        let mut raw: *mut c_void = ptr::null_mut();
        let bytes = len.max(1) * std::mem::size_of::<T>();
        let rc = unsafe { B::malloc(&mut raw, bytes) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
            _backend: PhantomData,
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
            B::memcpy_h2d(
                self.ptr.add(offset).cast::<c_void>(),
                src.as_ptr().cast::<c_void>(),
                bytes,
            )
        };
        if rc != 0 { Err(rc) } else { Ok(()) }
    }

    /// Strided 2D upload of `rows` rows of `row_elems` elements starting at `dst_col_offset`
    /// inside each `dst_row_stride`-element row, from tightly packed `src` (`rows * row_elems`).
    pub fn upload_strided_2d(
        &mut self,
        dst_col_offset: usize,
        dst_row_stride: usize,
        src: &[T],
        row_elems: usize,
        rows: usize,
    ) -> Result<(), i32> {
        if rows == 0 || row_elems == 0 {
            return Ok(());
        }
        assert!(dst_col_offset + row_elems <= dst_row_stride);
        assert!(rows * dst_row_stride <= self.len);
        assert!(rows * row_elems <= src.len());
        let elem = std::mem::size_of::<T>();
        let rc = unsafe {
            B::memcpy_h2d_2d(
                self.ptr.add(dst_col_offset).cast::<c_void>(),
                dst_row_stride * elem,
                src.as_ptr().cast::<c_void>(),
                row_elems * elem,
                row_elems * elem,
                rows,
            )
        };
        if rc != 0 { Err(rc) } else { Ok(()) }
    }

    pub(crate) unsafe fn upload_async(&mut self, src: &[T]) -> Result<(), i32> {
        assert!(src.len() <= self.len);
        if src.is_empty() {
            return Ok(());
        }
        let bytes = std::mem::size_of_val(src);
        let rc = unsafe {
            B::memcpy_h2d_async(
                self.ptr.cast::<c_void>(),
                src.as_ptr().cast::<c_void>(),
                bytes,
            )
        };
        if rc != 0 { Err(rc) } else { Ok(()) }
    }

    pub(crate) unsafe fn upload_strided_2d_async(
        &mut self,
        dst_col_offset: usize,
        dst_row_stride: usize,
        src: &[T],
        row_elems: usize,
        rows: usize,
    ) -> Result<(), i32> {
        if rows == 0 || row_elems == 0 {
            return Ok(());
        }
        assert!(dst_col_offset + row_elems <= dst_row_stride);
        assert!(rows * dst_row_stride <= self.len);
        assert!(rows * row_elems <= src.len());
        let elem = std::mem::size_of::<T>();
        let rc = unsafe {
            B::memcpy_h2d_2d_async(
                self.ptr.add(dst_col_offset).cast::<c_void>(),
                dst_row_stride * elem,
                src.as_ptr().cast::<c_void>(),
                row_elems * elem,
                row_elems * elem,
                rows,
            )
        };
        if rc != 0 { Err(rc) } else { Ok(()) }
    }

    pub(crate) unsafe fn download_async(&self, dst: &mut [T]) -> Result<(), i32> {
        assert!(dst.len() <= self.len);
        if dst.is_empty() {
            return Ok(());
        }
        let bytes = std::mem::size_of_val(dst);
        let rc = unsafe {
            B::memcpy_d2h_async(
                dst.as_mut_ptr().cast::<c_void>(),
                self.ptr.cast::<c_void>(),
                bytes,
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
            B::memcpy_d2h(
                dst.as_mut_ptr().cast::<c_void>(),
                self.ptr.cast::<c_void>(),
                bytes,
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

impl<B: GpuBackend, T> Drop for GpuBuf<B, T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = B::free(self.ptr.cast::<c_void>());
            }
        }
    }
}

/// Page-locked pinned host buffer for high-bandwidth DMA transfers (`hipHostMalloc`/`cudaMallocHost`),
/// falling back gracefully to standard heap memory if pinned allocation fails.
struct PinnedBuf<B: GpuBackend, T: Copy + Default> {
    ptr: *mut T,
    len: usize,
    pinned: bool,
    fallback: Vec<T>,
    _backend: PhantomData<B>,
}

impl<B: GpuBackend, T: Copy + Default> PinnedBuf<B, T> {
    fn alloc(len: usize) -> Self {
        let mut raw: *mut c_void = ptr::null_mut();
        let bytes = len.max(1) * std::mem::size_of::<T>();
        let rc = unsafe { B::host_malloc(&mut raw, bytes) };
        if rc == 0 && !raw.is_null() {
            let typed = raw.cast::<T>();
            // Zero-initialize so reads before writes are always well-defined.
            unsafe {
                ptr::write_bytes(typed, 0, len.max(1));
            }
            Self {
                ptr: typed,
                len,
                pinned: true,
                fallback: Vec::new(),
                _backend: PhantomData,
            }
        } else {
            let mut fallback = vec![T::default(); len];
            let ptr = fallback.as_mut_ptr();
            Self {
                ptr,
                len,
                pinned: false,
                fallback,
                _backend: PhantomData,
            }
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        if self.pinned {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        } else {
            &self.fallback
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        if self.pinned {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        } else {
            &mut self.fallback
        }
    }
}

impl<B: GpuBackend, T: Copy + Default> Drop for PinnedBuf<B, T> {
    fn drop(&mut self) {
        if self.pinned && !self.ptr.is_null() {
            unsafe {
                let _ = B::host_free(self.ptr.cast::<c_void>());
            }
        }
    }
}

impl<B: GpuBackend, T: Copy + Default> std::ops::Deref for PinnedBuf<B, T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<B: GpuBackend, T: Copy + Default> std::ops::DerefMut for PinnedBuf<B, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

/// Reusable GPU workspace for batched multi-head `SemanticField` compaction.
///
/// Preallocates device and host staging buffers once, executes single-round compactions
/// (`n_wells <= 1024`) with zero intermediate host allocations, and splits `n_wells > 1024`
/// into rounds over reusable flat staging buffers.
pub struct GpuFieldCompactor<B: GpuBackend> {
    num_heads: usize,
    head_dim: usize,
    cap_wells: usize,
    d_k: GpuBuf<B, f32>,
    d_v: GpuBuf<B, f32>,
    d_kn: GpuBuf<B, f32>,
    d_m: GpuBuf<B, f32>,
    d_tp: GpuBuf<B, f64>,
    d_r: GpuBuf<B, f32>,
    d_t: GpuBuf<B, u16>,
    d_rb: GpuBuf<B, NmPairResult>,
    d_gb: GpuBuf<B, NmPairResult>,
    h_k: PinnedBuf<B, f32>,
    h_v: PinnedBuf<B, f32>,
    h_kn: PinnedBuf<B, f32>,
    h_m: PinnedBuf<B, f32>,
    h_tp: PinnedBuf<B, f64>,
    h_r: PinnedBuf<B, f32>,
    h_t: PinnedBuf<B, u16>,
    // Flat reusable carry-over buffers used only when `n0 > MAX_FUSED_WELLS` (multi-round).
    cur_k: Vec<f32>,
    cur_v: Vec<f32>,
    cur_kn: Vec<f32>,
    cur_m: Vec<f32>,
    cur_tp: Vec<f64>,
    cur_r: Vec<f32>,
    cur_t: Vec<u16>,
    // GPU-resident compaction state (keeps `resident_cap` compacted wells live in VRAM at stride `resident_stride`).
    resident_valid: bool,
    resident_cap: usize,
    resident_stride: usize,
    resident_pending_merges: u64,
}

// SAFETY: `GpuFieldCompactor` owns its device allocations exclusively and only accesses
// them under `&mut self`.
unsafe impl<B: GpuBackend> Send for GpuFieldCompactor<B> {}

impl<B: GpuBackend> GpuFieldCompactor<B> {
    pub fn new(num_heads: usize, max_wells: usize, head_dim: usize) -> Result<Self, i32> {
        let cap_wells = max_wells.clamp(1, MAX_FUSED_WELLS);
        let total = num_heads * cap_wells;
        let vec_len = total * head_dim;
        Ok(Self {
            num_heads,
            head_dim,
            cap_wells,
            d_k: GpuBuf::alloc(vec_len)?,
            d_v: GpuBuf::alloc(vec_len)?,
            d_kn: GpuBuf::alloc(total)?,
            d_m: GpuBuf::alloc(total)?,
            d_tp: GpuBuf::alloc(total)?,
            d_r: GpuBuf::alloc(total)?,
            d_t: GpuBuf::alloc(total)?,
            d_rb: GpuBuf::alloc(total)?,
            d_gb: GpuBuf::alloc(num_heads.max(1))?,
            h_k: PinnedBuf::alloc(vec_len),
            h_v: PinnedBuf::alloc(vec_len),
            h_kn: PinnedBuf::alloc(total),
            h_m: PinnedBuf::alloc(total),
            h_tp: PinnedBuf::alloc(total),
            h_r: PinnedBuf::alloc(total),
            h_t: PinnedBuf::alloc(total),
            cur_k: Vec::new(),
            cur_v: Vec::new(),
            cur_kn: Vec::new(),
            cur_m: Vec::new(),
            cur_tp: Vec::new(),
            cur_r: Vec::new(),
            cur_t: Vec::new(),
            resident_valid: false,
            resident_cap: 0,
            resident_stride: 0,
            resident_pending_merges: 0,
        })
    }

    /// Invalidates any GPU-resident well cache (call if `field` was mutated externally on CPU).
    pub fn invalidate_resident(&mut self) {
        self.resident_valid = false;
        self.resident_pending_merges = 0;
    }

    /// Returns `true` when compacted gist wells are currently held live in VRAM without host sync.
    pub fn is_resident(&self) -> bool {
        self.resident_valid
    }

    /// Downloads GPU-resident compacted gist wells back into `field` on host RAM.
    pub fn sync_resident_to_host(&mut self, field: &mut SemanticField) -> Result<(), i32> {
        if !self.resident_valid {
            return Ok(());
        }
        let num_heads = self.num_heads;
        let stride = self.resident_stride;
        let cap = self.resident_cap;
        let d = self.head_dim;
        let total = num_heads * stride;
        let vec_total = total * d;

        unsafe {
            self.d_k.download_async(&mut self.h_k[..vec_total])?;
            self.d_v.download_async(&mut self.h_v[..vec_total])?;
            self.d_kn.download_async(&mut self.h_kn[..total])?;
            self.d_m.download_async(&mut self.h_m[..total])?;
            self.d_tp.download_async(&mut self.h_tp[..total])?;
            self.d_r.download_async(&mut self.h_r[..total])?;
            self.d_t.download_async(&mut self.h_t[..total])?;
        }
        B::device_synchronize()?;

        let per_head_merges = self.resident_pending_merges;
        let heads_ptr = field.heads_mut().as_mut_ptr() as usize;
        let hk = self.h_k.as_slice();
        let hv = self.h_v.as_slice();
        let hkn = self.h_kn.as_slice();
        let hm = self.h_m.as_slice();
        let htp = self.h_tp.as_slice();
        let hr = self.h_r.as_slice();
        let ht = self.h_t.as_slice();

        narmer_core::pool::parallel_for(num_heads, |h| {
            let src_base = h * stride;
            let src_vec = src_base * d;
            // SAFETY: Each `h` accesses a distinct `HeadField` element in `field.heads_mut()`.
            let head = unsafe { &mut *(heads_ptr as *mut narmer_core::HeadField).add(h) };
            head.apply_external_merge(
                cap,
                &hk[src_vec..src_vec + cap * d],
                &hv[src_vec..src_vec + cap * d],
                &hkn[src_base..src_base + cap],
                &hm[src_base..src_base + cap],
                &htp[src_base..src_base + cap],
                &hr[src_base..src_base + cap],
                &ht[src_base..src_base + cap],
                per_head_merges,
            );
        });
        self.resident_pending_merges = 0;
        Ok(())
    }

    /// GPU-resident bridge compaction: keeps the compacted `gist_cap` wells live in VRAM across
    /// consecutive flushes and uploads ONLY newly drained bridge wells (zero full-pool H2D and
    /// zero D2H download until [`Self::sync_resident_to_host`] is called).
    pub fn compact_field_resident(&mut self, field: &mut SemanticField) -> Result<u64, i32> {
        let cfg = field.config().clone();
        let target_cap = cfg.gist_cap;
        let num_heads = field.heads().len();
        if num_heads == 0 {
            return Ok(0);
        }
        let before_n = field.heads()[0].gist_len();
        field.drain_bridges_unmerged();
        let after_n = field.heads()[0].gist_len();
        if after_n <= target_cap && field.heads().iter().all(|h| h.gist_len() <= target_cap) {
            return Ok(0);
        }

        let uniform = field.heads().iter().all(|h| h.gist_len() == after_n);
        let d = cfg.head_dim;
        let added = after_n.saturating_sub(before_n);

        // Steady-state GPU-resident fast path: `target_cap` compacted wells already sit in VRAM
        // at stride `n_round = target_cap + added`, so upload ONLY the `added` new bridge wells!
        if self.resident_valid
            && uniform
            && added > 0
            && before_n == target_cap
            && self.resident_cap == target_cap
            && self.resident_stride == after_n
            && after_n <= MAX_FUSED_WELLS
            && num_heads == self.num_heads
            && d == self.head_dim
        {
            let n_round = after_n;
            let focus = field.heads()[0].active_focus_topic();
            let heads = field.heads();

            // Pack only the `added` new wells per head tightly into pinned host buffers in parallel,
            // then upload all heads in 7 single 2D-DMA transfers instead of 7 * num_heads copies!
            let hk_ptr = self.h_k.as_mut_slice().as_mut_ptr() as usize;
            let hv_ptr = self.h_v.as_mut_slice().as_mut_ptr() as usize;
            let hkn_ptr = self.h_kn.as_mut_slice().as_mut_ptr() as usize;
            let hm_ptr = self.h_m.as_mut_slice().as_mut_ptr() as usize;
            let htp_ptr = self.h_tp.as_mut_slice().as_mut_ptr() as usize;
            let hr_ptr = self.h_r.as_mut_slice().as_mut_ptr() as usize;
            let ht_ptr = self.h_t.as_mut_slice().as_mut_ptr() as usize;

            narmer_core::pool::parallel_for(num_heads, |h| {
                let wells = heads[h].wells();
                let base_slot = h * added;
                for j in 0..added {
                    let w = &wells[target_cap + j];
                    let slot = base_slot + j;
                    let voff = slot * d;
                    unsafe {
                        ptr::copy_nonoverlapping(w.k_pre.as_ptr(), (hk_ptr as *mut f32).add(voff), d);
                        ptr::copy_nonoverlapping(w.v.as_ptr(), (hv_ptr as *mut f32).add(voff), d);
                        *(hkn_ptr as *mut f32).add(slot) = w.k_norm;
                        *(hm_ptr as *mut f32).add(slot) = w.mass;
                        *(htp_ptr as *mut f64).add(slot) = w.pos;
                        *(hr_ptr as *mut f32).add(slot) = w.read_ema;
                        *(ht_ptr as *mut u16).add(slot) = w.topic_id;
                    }
                }
            });

            let packed_sc = num_heads * added;
            let packed_vec = packed_sc * d;
            // Pipeline all 7 pinned 2D DMA uploads + merge kernel on stream 0 with a single
            // device sync overlapped with host well-count truncation.
            unsafe {
                self.d_k.upload_strided_2d_async(
                    target_cap * d,
                    n_round * d,
                    &self.h_k[..packed_vec],
                    added * d,
                    num_heads,
                )?;
                self.d_v.upload_strided_2d_async(
                    target_cap * d,
                    n_round * d,
                    &self.h_v[..packed_vec],
                    added * d,
                    num_heads,
                )?;
                self.d_kn.upload_strided_2d_async(
                    target_cap,
                    n_round,
                    &self.h_kn[..packed_sc],
                    added,
                    num_heads,
                )?;
                self.d_m.upload_strided_2d_async(
                    target_cap,
                    n_round,
                    &self.h_m[..packed_sc],
                    added,
                    num_heads,
                )?;
                self.d_tp.upload_strided_2d_async(
                    target_cap,
                    n_round,
                    &self.h_tp[..packed_sc],
                    added,
                    num_heads,
                )?;
                self.d_r.upload_strided_2d_async(
                    target_cap,
                    n_round,
                    &self.h_r[..packed_sc],
                    added,
                    num_heads,
                )?;
                self.d_t.upload_strided_2d_async(
                    target_cap,
                    n_round,
                    &self.h_t[..packed_sc],
                    added,
                    num_heads,
                )?;

                B::launch_merge_to_budget_batched_async(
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
            }

            // Trim the drained host wells back to `target_cap` placeholder count while GPU executes,
            // then synchronize once so pinned staging buffers are safe to reuse on the next call.
            for head in field.heads_mut() {
                head.truncate_wells_for_gpu_resident(target_cap);
            }
            B::device_synchronize()?;
            self.resident_pending_merges += added as u64;
            return Ok((added as u64) * (num_heads as u64));
        }

        // First call or stride change: sync any prior resident state, then run full compaction
        // and leave the result resident in VRAM if it fits in a single round.
        if self.resident_valid {
            // Re-sync existing resident wells before full compaction.
            self.sync_resident_to_host(field)?;
            self.resident_valid = false;
        }
        let merges = self.compact_field_already_drained(field)?;
        if uniform && after_n <= MAX_FUSED_WELLS && after_n > target_cap {
            self.resident_valid = true;
            self.resident_cap = target_cap;
            self.resident_stride = after_n;
            self.resident_pending_merges = 0;
        }
        Ok(merges)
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

    fn run_gpu_round(
        &mut self,
        num_heads: usize,
        n_round: usize,
        target_cap: usize,
        cfg: &NarmerConfig,
        focus: Option<u16>,
    ) -> Result<(), i32> {
        let round_total = num_heads * n_round;
        let round_vec = round_total * cfg.head_dim;

        unsafe {
            self.d_k.upload_async(&self.h_k[..round_vec])?;
            self.d_v.upload_async(&self.h_v[..round_vec])?;
            self.d_kn.upload_async(&self.h_kn[..round_total])?;
            self.d_m.upload_async(&self.h_m[..round_total])?;
            self.d_tp.upload_async(&self.h_tp[..round_total])?;
            self.d_r.upload_async(&self.h_r[..round_total])?;
            self.d_t.upload_async(&self.h_t[..round_total])?;

            B::launch_merge_to_budget_batched_async(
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
                cfg,
                focus,
            )?;

            self.d_k.download_async(&mut self.h_k[..round_vec])?;
            self.d_v.download_async(&mut self.h_v[..round_vec])?;
            self.d_kn.download_async(&mut self.h_kn[..round_total])?;
            self.d_m.download_async(&mut self.h_m[..round_total])?;
            self.d_tp.download_async(&mut self.h_tp[..round_total])?;
            self.d_r.download_async(&mut self.h_r[..round_total])?;
            self.d_t.download_async(&mut self.h_t[..round_total])?;
        }
        B::device_synchronize()?;
        Ok(())
    }

    /// Drains pending bridges in `field` and compacts all heads to `cfg.gist_cap` on GPU.
    /// Returns the total number of pairwise merges executed across all heads.
    pub fn compact_field(&mut self, field: &mut SemanticField) -> Result<u64, i32> {
        self.resident_valid = false;
        self.resident_pending_merges = 0;
        field.drain_bridges_unmerged();
        self.compact_field_already_drained(field)
    }

    fn compact_field_already_drained(&mut self, field: &mut SemanticField) -> Result<u64, i32> {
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
        if !uniform || n0 <= target_cap {
            field.flush_bridges();
            return Ok(0);
        }

        let focus = field.heads()[0].active_focus_topic();
        let per_head_merges = (n0 - target_cap) as u64;
        let total_merges = per_head_merges * (num_heads as u64);

        // Single-round zero-allocation fast path with parallel pack/unpack over pinned memory.
        if n0 <= MAX_FUSED_WELLS {
            self.ensure_capacity(num_heads, n0, d)?;
            let heads = field.heads();
            let hk_ptr = self.h_k.as_mut_slice().as_mut_ptr() as usize;
            let hv_ptr = self.h_v.as_mut_slice().as_mut_ptr() as usize;
            let hkn_ptr = self.h_kn.as_mut_slice().as_mut_ptr() as usize;
            let hm_ptr = self.h_m.as_mut_slice().as_mut_ptr() as usize;
            let htp_ptr = self.h_tp.as_mut_slice().as_mut_ptr() as usize;
            let hr_ptr = self.h_r.as_mut_slice().as_mut_ptr() as usize;
            let ht_ptr = self.h_t.as_mut_slice().as_mut_ptr() as usize;

            narmer_core::pool::parallel_for(num_heads, |h| {
                let dst_base = h * n0;
                let wells = heads[h].wells();
                for (j, w) in wells.iter().enumerate() {
                    let slot = dst_base + j;
                    let voff = slot * d;
                    unsafe {
                        ptr::copy_nonoverlapping(w.k_pre.as_ptr(), (hk_ptr as *mut f32).add(voff), d);
                        ptr::copy_nonoverlapping(w.v.as_ptr(), (hv_ptr as *mut f32).add(voff), d);
                        *(hkn_ptr as *mut f32).add(slot) = w.k_norm;
                        *(hm_ptr as *mut f32).add(slot) = w.mass;
                        *(htp_ptr as *mut f64).add(slot) = w.pos;
                        *(hr_ptr as *mut f32).add(slot) = w.read_ema;
                        *(ht_ptr as *mut u16).add(slot) = w.topic_id;
                    }
                }
            });

            self.run_gpu_round(num_heads, n0, target_cap, &cfg, focus)?;

            let heads_ptr = field.heads_mut().as_mut_ptr() as usize;
            let hk = self.h_k.as_slice();
            let hv = self.h_v.as_slice();
            let hkn = self.h_kn.as_slice();
            let hm = self.h_m.as_slice();
            let htp = self.h_tp.as_slice();
            let hr = self.h_r.as_slice();
            let ht = self.h_t.as_slice();

            narmer_core::pool::parallel_for(num_heads, |h| {
                let src_base = h * n0;
                let src_vec = src_base * d;
                let head = unsafe { &mut *(heads_ptr as *mut narmer_core::HeadField).add(h) };
                head.apply_external_merge(
                    target_cap,
                    &hk[src_vec..src_vec + target_cap * d],
                    &hv[src_vec..src_vec + target_cap * d],
                    &hkn[src_base..src_base + target_cap],
                    &hm[src_base..src_base + target_cap],
                    &htp[src_base..src_base + target_cap],
                    &hr[src_base..src_base + target_cap],
                    &ht[src_base..src_base + target_cap],
                    per_head_merges,
                );
            });
            return Ok(total_merges);
        }

        // Multi-round path (`n0 > MAX_FUSED_WELLS`) using flat reusable carry-over buffers.
        let max_chunk = MAX_FUSED_WELLS.saturating_sub(target_cap).max(1);
        let cur_slots = num_heads * target_cap;
        let cur_vec = cur_slots * d;
        self.cur_k.resize(cur_vec, 0.0);
        self.cur_v.resize(cur_vec, 0.0);
        self.cur_kn.resize(cur_slots, 0.0);
        self.cur_m.resize(cur_slots, 0.0);
        self.cur_tp.resize(cur_slots, 0.0);
        self.cur_r.resize(cur_slots, 0.0);
        self.cur_t.resize(cur_slots, 0);

        for h in 0..num_heads {
            let c_base = h * target_cap;
            let wells = field.heads()[h].wells();
            for (j, w) in wells.iter().take(target_cap).enumerate() {
                let slot = c_base + j;
                let voff = slot * d;
                self.cur_k[voff..voff + d].copy_from_slice(&w.k_pre);
                self.cur_v[voff..voff + d].copy_from_slice(&w.v);
                self.cur_kn[slot] = w.k_norm;
                self.cur_m[slot] = w.mass;
                self.cur_tp[slot] = w.pos;
                self.cur_r[slot] = w.read_ema;
                self.cur_t[slot] = w.topic_id;
            }
        }

        let mut cursor = target_cap;
        while cursor < n0 {
            let take = (n0 - cursor).min(max_chunk);
            let n_round = target_cap + take;
            self.ensure_capacity(num_heads, n_round, d)?;

            for h in 0..num_heads {
                let dst_base = h * n_round;
                let dst_vec_base = dst_base * d;
                let c_base = h * target_cap;
                let c_vec_base = c_base * d;

                self.h_k[dst_vec_base..dst_vec_base + target_cap * d]
                    .copy_from_slice(&self.cur_k[c_vec_base..c_vec_base + target_cap * d]);
                self.h_v[dst_vec_base..dst_vec_base + target_cap * d]
                    .copy_from_slice(&self.cur_v[c_vec_base..c_vec_base + target_cap * d]);
                self.h_kn[dst_base..dst_base + target_cap]
                    .copy_from_slice(&self.cur_kn[c_base..c_base + target_cap]);
                self.h_m[dst_base..dst_base + target_cap]
                    .copy_from_slice(&self.cur_m[c_base..c_base + target_cap]);
                self.h_tp[dst_base..dst_base + target_cap]
                    .copy_from_slice(&self.cur_tp[c_base..c_base + target_cap]);
                self.h_r[dst_base..dst_base + target_cap]
                    .copy_from_slice(&self.cur_r[c_base..c_base + target_cap]);
                self.h_t[dst_base..dst_base + target_cap]
                    .copy_from_slice(&self.cur_t[c_base..c_base + target_cap]);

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

            self.run_gpu_round(num_heads, n_round, target_cap, &cfg, focus)?;

            for h in 0..num_heads {
                let src_base = h * n_round;
                let src_vec_base = src_base * d;
                let c_base = h * target_cap;
                let c_vec_base = c_base * d;

                self.cur_k[c_vec_base..c_vec_base + target_cap * d]
                    .copy_from_slice(&self.h_k[src_vec_base..src_vec_base + target_cap * d]);
                self.cur_v[c_vec_base..c_vec_base + target_cap * d]
                    .copy_from_slice(&self.h_v[src_vec_base..src_vec_base + target_cap * d]);
                self.cur_kn[c_base..c_base + target_cap]
                    .copy_from_slice(&self.h_kn[src_base..src_base + target_cap]);
                self.cur_m[c_base..c_base + target_cap]
                    .copy_from_slice(&self.h_m[src_base..src_base + target_cap]);
                self.cur_tp[c_base..c_base + target_cap]
                    .copy_from_slice(&self.h_tp[src_base..src_base + target_cap]);
                self.cur_r[c_base..c_base + target_cap]
                    .copy_from_slice(&self.h_r[src_base..src_base + target_cap]);
                self.cur_t[c_base..c_base + target_cap]
                    .copy_from_slice(&self.h_t[src_base..src_base + target_cap]);
            }

            cursor += take;
        }

        for (h, head) in field.heads_mut().iter_mut().enumerate() {
            let c_base = h * target_cap;
            let c_vec_base = c_base * d;
            head.apply_external_merge(
                target_cap,
                &self.cur_k[c_vec_base..c_vec_base + target_cap * d],
                &self.cur_v[c_vec_base..c_vec_base + target_cap * d],
                &self.cur_kn[c_base..c_base + target_cap],
                &self.cur_m[c_base..c_base + target_cap],
                &self.cur_tp[c_base..c_base + target_cap],
                &self.cur_r[c_base..c_base + target_cap],
                &self.cur_t[c_base..c_base + target_cap],
                per_head_merges,
            );
        }
        Ok(total_merges)
    }
}

/// GPU VRAM-resident orbital dense similarity scorer (`Q @ D^T`) parameterized over [`GpuBackend`].
///
/// Keeps unit-normalized document embeddings resident in VRAM with incremental per-doc H2D
/// uploads and reuses host query staging buffers across turns.
pub struct GpuDenseScorer<B: GpuBackend> {
    dim: usize,
    doc_cap: usize,
    doc_count: usize,
    host_docs: Vec<f32>,
    host_queries: Vec<f32>,
    d_docs: Option<GpuBuf<B, f32>>,
    d_queries: Option<GpuBuf<B, f32>>,
    q_cap: usize,
    d_scores: Option<GpuBuf<B, f32>>,
    score_cap: usize,
}

// SAFETY: Device allocations are owned exclusively by `GpuDenseScorer` under `&mut self`.
unsafe impl<B: GpuBackend> Send for GpuDenseScorer<B> {}

impl<B: GpuBackend> GpuDenseScorer<B> {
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
            host_queries: Vec::new(),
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

    fn gpu_err(op: &str, rc: i32) -> io::Error {
        io::Error::other(format!("{} {op} failed with error code {rc}", B::NAME))
    }

    fn ensure_doc_capacity(&mut self, needed: usize) -> io::Result<()> {
        if needed <= self.doc_cap && self.d_docs.is_some() {
            return Ok(());
        }
        let new_cap = needed.next_power_of_two().max(64);
        let mut buf = GpuBuf::<B, f32>::alloc(new_cap * self.dim)
            .map_err(|e| Self::gpu_err("malloc", e))?;
        if !self.host_docs.is_empty() {
            buf.upload(&self.host_docs)
                .map_err(|e| Self::gpu_err("memcpy H2D", e))?;
        }
        self.d_docs = Some(buf);
        self.doc_cap = new_cap;
        Ok(())
    }
}

impl<B: GpuBackend> DenseScorer for GpuDenseScorer<B> {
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
        if !needs_realloc
            && let Some(ref mut d_docs) = self.d_docs
        {
            d_docs
                .upload_at(doc_id * self.dim, emb)
                .map_err(|e| Self::gpu_err("memcpy H2D", e))?;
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
        self.host_queries.clear();
        self.host_queries.reserve(queries.len() * self.dim);
        for q in queries {
            if q.len() != self.dim {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("query dim mismatch: got {}, expected {}", q.len(), self.dim),
                ));
            }
            self.host_queries.extend_from_slice(q);
        }

        if queries.len() > self.q_cap || self.d_queries.is_none() {
            let cap = queries.len().next_power_of_two().max(8);
            self.d_queries = Some(
                GpuBuf::<B, f32>::alloc(cap * self.dim)
                    .map_err(|e| Self::gpu_err("malloc", e))?,
            );
            self.q_cap = cap;
        }
        let score_elems = queries.len() * n_docs;
        if score_elems > self.score_cap || self.d_scores.is_none() {
            let cap = score_elems.next_power_of_two().max(256);
            self.d_scores = Some(
                GpuBuf::<B, f32>::alloc(cap).map_err(|e| Self::gpu_err("malloc", e))?,
            );
            self.score_cap = cap;
        }

        let Some(ref mut d_q) = self.d_queries else {
            return Err(io::Error::other("query GPU buffer missing"));
        };
        let Some(ref d_docs) = self.d_docs else {
            return Err(io::Error::other("document GPU buffer missing"));
        };
        let Some(ref mut d_scores) = self.d_scores else {
            return Err(io::Error::other("score GPU buffer missing"));
        };

        d_q.upload(&self.host_queries)
            .map_err(|e| Self::gpu_err("memcpy H2D", e))?;
        B::launch_dense_score_batch(d_q, d_docs, d_scores, queries.len(), n_docs, self.dim)
            .map_err(|e| Self::gpu_err("nm_dense_score_batch", e))?;

        let mut raw = vec![0.0_f32; score_elems];
        d_scores
            .download(&mut raw)
            .map_err(|e| Self::gpu_err("memcpy D2H", e))?;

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

/// Optional VRAM scratch workspace allocated lazily for stride repacking inside [`GpuZeroCopyField`].
struct RepackScratch<B: GpuBackend> {
    d_k: GpuBuf<B, f32>,
    d_v: GpuBuf<B, f32>,
    d_kn: GpuBuf<B, f32>,
    d_m: GpuBuf<B, f32>,
    d_tp: GpuBuf<B, f64>,
    d_r: GpuBuf<B, f32>,
    d_t: GpuBuf<B, u16>,
}

/// Optional VRAM staging buffers allocated lazily for overlapping window shifts in [`GpuZeroCopyField`].
struct WindowStaging<B: GpuBackend> {
    cap_slots: usize,
    k_buf: GpuBuf<B, f32>,
    v_buf: GpuBuf<B, f32>,
    h_k_ptrs: PinnedBuf<B, *mut c_void>,
    h_v_ptrs: PinnedBuf<B, *mut c_void>,
    d_k_ptrs: GpuBuf<B, *mut c_void>,
    d_v_ptrs: GpuBuf<B, *mut c_void>,
}

/// 100% zero-copy GPU-to-GPU Tier 1 field workspace for unmodified inference engines.
///
/// Accepts raw per-layer engine KV cache device pointers in native `FP32`, `BF16`, or `FP16`
/// (interleaved or head-major) and executes inverse-RoPE ingest, fused bilinear-Gram compaction,
/// forward-RoPE gist materialization, and composed-RoPE window shifting completely in VRAM with
/// **zero K/V transfers across PCIe**.
pub struct GpuZeroCopyField<B: GpuBackend> {
    cfg: NarmerConfig,
    num_global_layers: usize,
    num_kv_heads: usize,
    num_heads: usize,
    head_dim: usize,
    max_wells: usize,
    well_stride: usize,
    num_wells: usize,
    total_merges: u64,
    d_inv_freq: GpuBuf<B, f32>,
    d_k: GpuBuf<B, f32>,
    d_v: GpuBuf<B, f32>,
    d_kn: GpuBuf<B, f32>,
    d_m: GpuBuf<B, f32>,
    d_tp: GpuBuf<B, f64>,
    d_r: GpuBuf<B, f32>,
    d_t: GpuBuf<B, u16>,
    d_rb: GpuBuf<B, NmPairResult>,
    d_gb: GpuBuf<B, NmPairResult>,
    /// Cached device arrays of per-layer engine K/V pointers (uploaded only when pointers change).
    cached_k_ptrs: Vec<usize>,
    cached_v_ptrs: Vec<usize>,
    h_layer_k_ptrs: PinnedBuf<B, *mut c_void>,
    h_layer_v_ptrs: PinnedBuf<B, *mut c_void>,
    d_layer_k_ptrs: GpuBuf<B, *mut c_void>,
    d_layer_v_ptrs: GpuBuf<B, *mut c_void>,
    /// Pinned + device buffer for optional per-slot position arrays (`stored_pos` / `delta_pos`).
    h_pos: PinnedBuf<B, f32>,
    d_pos: GpuBuf<B, f32>,
    repack: Option<RepackScratch<B>>,
    win_staging: Option<WindowStaging<B>>,
}

impl<B: GpuBackend> GpuZeroCopyField<B> {
    /// Allocates a VRAM-resident zero-copy field sized for `cfg.gist_cap + cfg.bridge_cap`
    /// (up to `1024` wells per head) and uploads the model's RoPE `inv_freq` table once.
    pub fn new(cfg: NarmerConfig) -> Result<Self, i32> {
        let num_global_layers = cfg.num_global_layers.max(1);
        let num_kv_heads = cfg.num_kv_heads.max(1);
        let num_heads = num_global_layers * num_kv_heads;
        let head_dim = cfg.head_dim;
        let max_wells = if cfg.mode.uses_gist_field() {
            (cfg.gist_cap + cfg.bridge_cap.max(1)).clamp(1, MAX_FUSED_WELLS)
        } else {
            1
        };
        let total = num_heads * max_wells;
        let vec_len = total * head_dim;

        let rope = RopeTable::new(
            cfg.head_dim,
            cfg.rotary_dim,
            cfg.rope_layout,
            cfg.rope_theta,
            cfg.rope_scale,
            cfg.custom_inv_freq.as_deref(),
        );
        let inv_freq = rope.inv_freq();
        let d_inv_freq = if inv_freq.is_empty() {
            GpuBuf::alloc(1)?
        } else {
            GpuBuf::from_slice(inv_freq)?
        };

        Ok(Self {
            cfg,
            num_global_layers,
            num_kv_heads,
            num_heads,
            head_dim,
            max_wells,
            well_stride: max_wells,
            num_wells: 0,
            total_merges: 0,
            d_inv_freq,
            d_k: GpuBuf::alloc(vec_len)?,
            d_v: GpuBuf::alloc(vec_len)?,
            d_kn: GpuBuf::alloc(total)?,
            d_m: GpuBuf::alloc(total)?,
            d_tp: GpuBuf::alloc(total)?,
            d_r: GpuBuf::alloc(total)?,
            d_t: GpuBuf::alloc(total)?,
            d_rb: GpuBuf::alloc(total)?,
            d_gb: GpuBuf::alloc(num_heads)?,
            cached_k_ptrs: Vec::new(),
            cached_v_ptrs: Vec::new(),
            h_layer_k_ptrs: PinnedBuf::alloc(num_global_layers),
            h_layer_v_ptrs: PinnedBuf::alloc(num_global_layers),
            d_layer_k_ptrs: GpuBuf::alloc(num_global_layers)?,
            d_layer_v_ptrs: GpuBuf::alloc(num_global_layers)?,
            h_pos: PinnedBuf::alloc(max_wells),
            d_pos: GpuBuf::alloc(max_wells)?,
            repack: None,
            win_staging: None,
        })
    }

    /// Number of active gist/uncompacted wells currently held in VRAM per head.
    pub fn num_wells(&self) -> usize {
        self.num_wells
    }

    /// Maximum well capacity per head before compaction is required (`gist_cap + bridge_cap`).
    pub fn max_wells(&self) -> usize {
        self.max_wells
    }

    /// Current per-head well row stride in VRAM.
    pub fn well_stride(&self) -> usize {
        self.well_stride
    }

    /// Cumulative pairwise merges executed in VRAM across all heads.
    pub fn total_merges(&self) -> u64 {
        self.total_merges
    }

    /// Resets active well count to zero (retaining all VRAM allocations for reuse).
    pub fn reset(&mut self) {
        self.num_wells = 0;
        self.well_stride = self.max_wells;
        self.total_merges = 0;
    }

    /// Returns a reference to the immutable configuration this field was built with.
    pub fn config(&self) -> &NarmerConfig {
        &self.cfg
    }

    fn upload_layer_ptrs_if_changed(
        &mut self,
        layer_k_ptrs: &[*mut c_void],
        layer_v_ptrs: &[*mut c_void],
        stream: *mut c_void,
    ) -> Result<(), i32> {
        assert_eq!(layer_k_ptrs.len(), self.num_global_layers);
        assert_eq!(layer_v_ptrs.len(), self.num_global_layers);
        let k_same = self.cached_k_ptrs.len() == self.num_global_layers
            && self
                .cached_k_ptrs
                .iter()
                .zip(layer_k_ptrs.iter())
                .all(|(&a, &b)| a == b as usize);
        let v_same = self.cached_v_ptrs.len() == self.num_global_layers
            && self
                .cached_v_ptrs
                .iter()
                .zip(layer_v_ptrs.iter())
                .all(|(&a, &b)| a == b as usize);
        if k_same && v_same {
            return Ok(());
        }
        self.cached_k_ptrs.clear();
        self.cached_v_ptrs.clear();
        for i in 0..self.num_global_layers {
            self.h_layer_k_ptrs[i] = layer_k_ptrs[i];
            self.h_layer_v_ptrs[i] = layer_v_ptrs[i];
            self.cached_k_ptrs.push(layer_k_ptrs[i] as usize);
            self.cached_v_ptrs.push(layer_v_ptrs[i] as usize);
        }
        let bytes = self.num_global_layers * std::mem::size_of::<*mut c_void>();
        unsafe {
            let rc1 = B::memcpy_h2d_on_stream(
                self.d_layer_k_ptrs.as_mut_ptr().cast::<c_void>(),
                self.h_layer_k_ptrs.as_ptr().cast::<c_void>(),
                bytes,
                stream,
            );
            if rc1 != 0 {
                return Err(rc1);
            }
            let rc2 = B::memcpy_h2d_on_stream(
                self.d_layer_v_ptrs.as_mut_ptr().cast::<c_void>(),
                self.h_layer_v_ptrs.as_ptr().cast::<c_void>(),
                bytes,
                stream,
            );
            if rc2 != 0 {
                return Err(rc2);
            }
        }
        Ok(())
    }

    fn ensure_well_stride(&mut self, want_stride: usize, stream: *mut c_void) -> Result<(), i32> {
        if self.well_stride == want_stride {
            return Ok(());
        }
        if self.num_wells == 0 {
            self.well_stride = want_stride;
            return Ok(());
        }
        if self.repack.is_none() {
            let total = self.num_heads * self.max_wells;
            let vec_len = total * self.head_dim;
            self.repack = Some(RepackScratch {
                d_k: GpuBuf::alloc(vec_len)?,
                d_v: GpuBuf::alloc(vec_len)?,
                d_kn: GpuBuf::alloc(total)?,
                d_m: GpuBuf::alloc(total)?,
                d_tp: GpuBuf::alloc(total)?,
                d_r: GpuBuf::alloc(total)?,
                d_t: GpuBuf::alloc(total)?,
            });
        }
        let scratch = self.repack.as_mut().expect("repack scratch allocated");
        unsafe {
            B::launch_repack_wells_batched(
                &self.d_k,
                &self.d_v,
                &self.d_kn,
                &self.d_m,
                &self.d_tp,
                &self.d_r,
                &self.d_t,
                &mut scratch.d_k,
                &mut scratch.d_v,
                &mut scratch.d_kn,
                &mut scratch.d_m,
                &mut scratch.d_tp,
                &mut scratch.d_r,
                &mut scratch.d_t,
                self.num_heads,
                self.well_stride,
                want_stride,
                self.num_wells,
                self.head_dim,
                stream,
            )?;
        }
        std::mem::swap(&mut self.d_k, &mut scratch.d_k);
        std::mem::swap(&mut self.d_v, &mut scratch.d_v);
        std::mem::swap(&mut self.d_kn, &mut scratch.d_kn);
        std::mem::swap(&mut self.d_m, &mut scratch.d_m);
        std::mem::swap(&mut self.d_tp, &mut scratch.d_tp);
        std::mem::swap(&mut self.d_r, &mut scratch.d_r);
        std::mem::swap(&mut self.d_t, &mut scratch.d_t);
        self.well_stride = want_stride;
        Ok(())
    }

    /// Zero-copy ingest of `count` slots `[src_slot_start .. src_slot_start + count)` directly
    /// from the engine's GPU KV cache (`FP32` / `BF16` / `FP16`) into VRAM wells with fused
    /// inverse-RoPE and L2 norm calculation.
    ///
    /// # Safety
    /// Each pointer in `layer_k_ptrs` and `layer_v_ptrs` must be a valid device allocation for the
    /// described `layout` covering `[src_slot_start .. src_slot_start + count)`, and remain live
    /// until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ingest_from_kv_cache_on_stream(
        &mut self,
        layer_k_ptrs: &[*mut c_void],
        layer_v_ptrs: &[*mut c_void],
        layout: KvCacheLayout,
        src_slot_start: usize,
        count: usize,
        stored_pos_start: f32,
        stored_pos_arr: Option<&[f32]>,
        true_pos_start: u64,
        stream: *mut c_void,
    ) -> Result<usize, i32> {
        if count == 0 {
            return Ok(self.num_wells);
        }
        assert!(
            self.num_wells + count <= self.max_wells,
            "ingest count ({count}) + active wells ({}) exceeds max_wells ({}); compact first",
            self.num_wells,
            self.max_wells
        );
        self.upload_layer_ptrs_if_changed(layer_k_ptrs, layer_v_ptrs, stream)?;
        // Ensure well_stride can fit `num_wells + count`. In steady state (`gist_cap + bridge_cap`),
        // `well_stride` is already `gist_cap + bridge_cap`, so this is a zero-cost no-op.
        let needed_stride = self.num_wells + count;
        if self.well_stride < needed_stride {
            self.ensure_well_stride(needed_stride.max(self.max_wells), stream)?;
        }

        let pos_dev_ptr = if let Some(arr) = stored_pos_arr {
            assert_eq!(arr.len(), count);
            self.h_pos[..count].copy_from_slice(arr);
            let bytes = std::mem::size_of_val(arr);
            let rc = unsafe {
                B::memcpy_h2d_on_stream(
                    self.d_pos.as_mut_ptr().cast::<c_void>(),
                    self.h_pos.as_ptr().cast::<c_void>(),
                    bytes,
                    stream,
                )
            };
            if rc != 0 {
                return Err(rc);
            }
            self.d_pos.as_ptr()
        } else {
            ptr::null()
        };

        unsafe {
            B::launch_ingest_kv_cache_batched(
                self.d_layer_k_ptrs.as_ptr().cast::<*const c_void>(),
                self.d_layer_v_ptrs.as_ptr().cast::<*const c_void>(),
                pos_dev_ptr,
                &self.d_inv_freq,
                &mut self.d_k,
                &mut self.d_v,
                &mut self.d_kn,
                &mut self.d_m,
                &mut self.d_tp,
                &mut self.d_r,
                &mut self.d_t,
                self.num_global_layers,
                self.num_kv_heads,
                layout,
                src_slot_start,
                count,
                stored_pos_start,
                true_pos_start,
                self.well_stride,
                self.num_wells,
                &self.cfg,
                stream,
            )?;
        }
        self.num_wells += count;
        Ok(self.num_wells)
    }

    /// Compacts active VRAM wells down to `self.cfg.gist_cap` completely in-place on `stream`.
    /// Returns the number of pairwise merges queued across all heads.
    ///
    /// # Safety
    /// `stream` must be null (default stream) or a valid GPU stream handle.
    pub unsafe fn compact_in_vram_on_stream(
        &mut self,
        focus_topic: Option<u16>,
        stream: *mut c_void,
    ) -> Result<u64, i32> {
        let target_cap = self.cfg.gist_cap;
        if self.num_wells <= target_cap {
            return Ok(0);
        }
        // `nm_merge_to_budget_batched` indexes head `h` with stride `n_wells`.
        self.ensure_well_stride(self.num_wells, stream)?;
        let n_start = self.num_wells;
        unsafe {
            B::launch_merge_to_budget_batched_on_stream(
                &mut self.d_k,
                &mut self.d_v,
                &mut self.d_kn,
                &mut self.d_m,
                &mut self.d_tp,
                &mut self.d_r,
                &mut self.d_t,
                &mut self.d_rb,
                &mut self.d_gb,
                self.num_heads,
                n_start,
                target_cap,
                &self.cfg,
                focus_topic,
                stream,
            )?;
        }
        let merges = ((n_start - target_cap) * self.num_heads) as u64;
        self.num_wells = target_cap;
        self.total_merges += merges;
        Ok(merges)
    }

    /// Raw-pointer variant of [`Self::materialize_gist_to_kv_cache_on_stream`] accepting an
    /// engine-owned `attn_bias_out: Option<(*mut f32, usize)>` device pointer directly.
    ///
    /// # Safety
    /// Engine layer pointers and optional `attn_bias_out` must remain valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn materialize_gist_to_kv_cache_raw_on_stream(
        &mut self,
        layer_k_ptrs: &[*mut c_void],
        layer_v_ptrs: &[*mut c_void],
        attn_bias_out: Option<(*mut f32, usize)>,
        layout: KvCacheLayout,
        dst_slot_start: usize,
        dst_pos_start: f32,
        delta_pos: Option<&[f32]>,
        stream: *mut c_void,
    ) -> Result<(), i32> {
        let n_slots = self.num_wells;
        if n_slots == 0 {
            return Ok(());
        }
        self.upload_layer_ptrs_if_changed(layer_k_ptrs, layer_v_ptrs, stream)?;

        let pos_dev_ptr = if let Some(arr) = delta_pos {
            assert_eq!(arr.len(), n_slots);
            self.h_pos[..n_slots].copy_from_slice(arr);
            let bytes = std::mem::size_of_val(arr);
            let rc = unsafe {
                B::memcpy_h2d_on_stream(
                    self.d_pos.as_mut_ptr().cast::<c_void>(),
                    self.h_pos.as_ptr().cast::<c_void>(),
                    bytes,
                    stream,
                )
            };
            if rc != 0 {
                return Err(rc);
            }
            self.d_pos.as_ptr()
        } else {
            ptr::null()
        };

        let (bias_ptr, bias_stride) = match attn_bias_out {
            Some((ptr_raw, stride)) if !ptr_raw.is_null() => {
                assert!(dst_slot_start + n_slots <= stride);
                (ptr_raw, stride)
            }
            _ => (ptr::null_mut(), 0),
        };

        unsafe {
            B::launch_materialize_wells_to_kv_cache_batched(
                &self.d_k,
                &self.d_v,
                &self.d_m,
                pos_dev_ptr,
                &self.d_inv_freq,
                self.d_layer_k_ptrs.as_ptr(),
                self.d_layer_v_ptrs.as_ptr(),
                bias_ptr,
                self.num_global_layers,
                self.num_kv_heads,
                layout,
                self.well_stride,
                0,
                dst_slot_start,
                n_slots,
                bias_stride,
                dst_pos_start,
                &self.cfg,
                stream,
            )
        }
    }

    /// Zero-copy materialization of all active VRAM gist wells directly into the engine's
    /// `FP32` / `BF16` / `FP16` KV cache at `[dst_slot_start .. dst_slot_start + self.num_wells)`.
    ///
    /// Pass `delta_pos: None` for contiguous dense frame positions `dst_pos_start + slot` (zero
    /// host-to-device bytes), or `Some(positions)` for custom per-slot RoPE positions.
    ///
    /// # Safety
    /// Engine layer pointers and optional `attn_bias_out` must remain valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn materialize_gist_to_kv_cache_on_stream(
        &mut self,
        layer_k_ptrs: &[*mut c_void],
        layer_v_ptrs: &[*mut c_void],
        attn_bias_out: Option<(&mut GpuBuf<B, f32>, usize)>,
        layout: KvCacheLayout,
        dst_slot_start: usize,
        dst_pos_start: f32,
        delta_pos: Option<&[f32]>,
        stream: *mut c_void,
    ) -> Result<(), i32> {
        let raw_bias = attn_bias_out.map(|(buf, stride)| {
            assert!(self.num_heads * stride <= buf.len);
            (buf.as_mut_ptr(), stride)
        });
        unsafe {
            self.materialize_gist_to_kv_cache_raw_on_stream(
                layer_k_ptrs,
                layer_v_ptrs,
                raw_bias,
                layout,
                dst_slot_start,
                dst_pos_start,
                delta_pos,
                stream,
            )
        }
    }

    /// Zero-copy composed-RoPE shift of `count` exact tokens from `src_slot_start` to
    /// `dst_slot_start` inside the engine's `FP32` / `BF16` / `FP16` KV cache (`R(delta_pos)`).
    ///
    /// Automatically uses an internal VRAM staging pass when `[src..src+count)` and
    /// `[dst..dst+count)` overlap, and runs in 1 single kernel launch when non-overlapping.
    ///
    /// # Safety
    /// Engine layer pointers must be valid for both source and destination ranges until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn shift_window_in_kv_cache_on_stream(
        &mut self,
        layer_k_ptrs: &[*mut c_void],
        layer_v_ptrs: &[*mut c_void],
        layout: KvCacheLayout,
        src_slot_start: usize,
        dst_slot_start: usize,
        count: usize,
        delta_pos: f32,
        stream: *mut c_void,
    ) -> Result<(), i32> {
        if count == 0 || (src_slot_start == dst_slot_start && delta_pos == 0.0) {
            return Ok(());
        }
        self.upload_layer_ptrs_if_changed(layer_k_ptrs, layer_v_ptrs, stream)?;

        let disjoint =
            src_slot_start + count <= dst_slot_start || dst_slot_start + count <= src_slot_start;
        if disjoint {
            return unsafe {
                B::launch_shift_kv_cache_batched(
                    self.d_layer_k_ptrs.as_ptr().cast::<*const c_void>(),
                    self.d_layer_v_ptrs.as_ptr().cast::<*const c_void>(),
                    self.d_layer_k_ptrs.as_ptr(),
                    self.d_layer_v_ptrs.as_ptr(),
                    &self.d_inv_freq,
                    self.num_global_layers,
                    self.num_kv_heads,
                    layout,
                    src_slot_start,
                    layout,
                    dst_slot_start,
                    count,
                    delta_pos,
                    &self.cfg,
                    stream,
                )
            };
        }

        // Overlapping move: stage shifted FP32 copy in VRAM, then write cleanly to `dst_slot_start`.
        let need_alloc = self
            .win_staging
            .as_ref()
            .is_none_or(|s| s.cap_slots < count);
        if need_alloc {
            let cap = count.next_power_of_two().max(64);
            let layer_elems = cap * self.num_kv_heads * self.head_dim;
            let total_elems = self.num_global_layers * layer_elems;
            let k_buf = GpuBuf::<B, f32>::alloc(total_elems)?;
            let v_buf = GpuBuf::<B, f32>::alloc(total_elems)?;
            let mut h_k_ptrs = PinnedBuf::<B, *mut c_void>::alloc(self.num_global_layers);
            let mut h_v_ptrs = PinnedBuf::<B, *mut c_void>::alloc(self.num_global_layers);
            for l in 0..self.num_global_layers {
                unsafe {
                    h_k_ptrs[l] = k_buf.as_ptr().add(l * layer_elems) as *mut c_void;
                    h_v_ptrs[l] = v_buf.as_ptr().add(l * layer_elems) as *mut c_void;
                }
            }
            let mut d_k_ptrs = GpuBuf::<B, *mut c_void>::alloc(self.num_global_layers)?;
            let mut d_v_ptrs = GpuBuf::<B, *mut c_void>::alloc(self.num_global_layers)?;
            d_k_ptrs.upload(&h_k_ptrs)?;
            d_v_ptrs.upload(&h_v_ptrs)?;
            self.win_staging = Some(WindowStaging {
                cap_slots: cap,
                k_buf,
                v_buf,
                h_k_ptrs,
                h_v_ptrs,
                d_k_ptrs,
                d_v_ptrs,
            });
        }
        let st = self.win_staging.as_ref().expect("window staging allocated");
        let _ = (&st.k_buf, &st.v_buf, &st.h_k_ptrs, &st.h_v_ptrs);
        let stage_layout = KvCacheLayout::interleaved(self.num_kv_heads, self.head_dim, KvDtype::F32);

        unsafe {
            B::launch_shift_kv_cache_batched(
                self.d_layer_k_ptrs.as_ptr().cast::<*const c_void>(),
                self.d_layer_v_ptrs.as_ptr().cast::<*const c_void>(),
                st.d_k_ptrs.as_ptr(),
                st.d_v_ptrs.as_ptr(),
                &self.d_inv_freq,
                self.num_global_layers,
                self.num_kv_heads,
                layout,
                src_slot_start,
                stage_layout,
                0,
                count,
                delta_pos,
                &self.cfg,
                stream,
            )?;
            B::launch_shift_kv_cache_batched(
                st.d_k_ptrs.as_ptr().cast::<*const c_void>(),
                st.d_v_ptrs.as_ptr().cast::<*const c_void>(),
                self.d_layer_k_ptrs.as_ptr(),
                self.d_layer_v_ptrs.as_ptr(),
                &self.d_inv_freq,
                self.num_global_layers,
                self.num_kv_heads,
                stage_layout,
                0,
                layout,
                dst_slot_start,
                count,
                0.0,
                &self.cfg,
                stream,
            )
        }
    }

    /// Executes a complete 100% zero-copy compaction cycle asynchronously on `stream`:
    /// 1. Ingest `[evict_slot_start .. +evict_count)` from engine KV cache → VRAM wells (`inv_rope`).
    /// 2. Compact VRAM wells down to `cfg.gist_cap` in place (`merge_to_budget_batched`).
    /// 3. Materialize compacted gist wells directly into engine KV cache at `[gist_dst_slot ..)`.
    /// 4. Shift live window `[window_src_slot .. +window_count)` to `[window_dst_slot ..)` with
    ///    composed RoPE `R(window_dst_pos - window_src_pos)`.
    ///
    /// Returns `(merges_queued, active_gist_wells)`.
    ///
    /// # Safety
    /// All engine KV pointers and optional `attn_bias_out` must remain valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn step_compact_and_materialize_on_stream(
        &mut self,
        layer_k_ptrs: &[*mut c_void],
        layer_v_ptrs: &[*mut c_void],
        attn_bias_out: Option<(&mut GpuBuf<B, f32>, usize)>,
        layout: KvCacheLayout,
        evict_slot_start: usize,
        evict_count: usize,
        evict_stored_pos_start: f32,
        evict_true_pos_start: u64,
        gist_dst_slot: usize,
        gist_dst_pos_start: f32,
        window_src_slot: usize,
        window_dst_slot: usize,
        window_count: usize,
        window_delta_pos: f32,
        focus_topic: Option<u16>,
        stream: *mut c_void,
    ) -> Result<(u64, usize), i32> {
        unsafe {
            self.ingest_from_kv_cache_on_stream(
                layer_k_ptrs,
                layer_v_ptrs,
                layout,
                evict_slot_start,
                evict_count,
                evict_stored_pos_start,
                None,
                evict_true_pos_start,
                stream,
            )?;
            let merges = self.compact_in_vram_on_stream(focus_topic, stream)?;
            // Shift window first when `window_src_slot` overlaps `gist_dst_slot`, otherwise order
            // doesn't matter; doing window shift when `window_dst_slot >= gist_dst_slot + num_wells`
            // is always safe in either order, and shifting window first preserves any overlap!
            self.shift_window_in_kv_cache_on_stream(
                layer_k_ptrs,
                layer_v_ptrs,
                layout,
                window_src_slot,
                window_dst_slot,
                window_count,
                window_delta_pos,
                stream,
            )?;
            self.materialize_gist_to_kv_cache_on_stream(
                layer_k_ptrs,
                layer_v_ptrs,
                attn_bias_out,
                layout,
                gist_dst_slot,
                gist_dst_pos_start,
                None,
                stream,
            )?;
            Ok((merges, self.num_wells))
        }
    }
}

impl<B: GpuBackend> ZeroCopyField for GpuZeroCopyField<B> {
    fn backend_name(&self) -> &'static str {
        B::NAME
    }

    fn num_wells(&self) -> usize {
        self.num_wells
    }

    fn max_wells(&self) -> usize {
        self.max_wells
    }

    fn well_stride(&self) -> usize {
        self.well_stride
    }

    fn total_merges(&self) -> u64 {
        self.total_merges
    }

    fn reset(&mut self) {
        GpuZeroCopyField::reset(self);
    }

    fn config(&self) -> &NarmerConfig {
        &self.cfg
    }

    fn device_synchronize(&self) -> Result<(), ZeroCopyError> {
        B::device_synchronize().map_err(|code| ZeroCopyError::RuntimeCode {
            backend: B::NAME,
            code,
        })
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
        unsafe {
            self.ingest_from_kv_cache_on_stream(
                kv.layer_k_ptrs,
                kv.layer_v_ptrs,
                kv.layout,
                src_slot_start,
                count,
                stored_pos_start,
                stored_pos_arr,
                true_pos_start,
                stream,
            )
        }
        .map_err(|code| ZeroCopyError::RuntimeCode {
            backend: B::NAME,
            code,
        })
    }

    unsafe fn compact_on_stream(
        &mut self,
        focus_topic: Option<u16>,
        stream: *mut c_void,
    ) -> Result<u64, ZeroCopyError> {
        unsafe { self.compact_in_vram_on_stream(focus_topic, stream) }.map_err(|code| {
            ZeroCopyError::RuntimeCode {
                backend: B::NAME,
                code,
            }
        })
    }

    unsafe fn materialize_gist_on_stream(
        &mut self,
        kv: &KvCacheView<'_>,
        dst_slot_start: usize,
        dst_pos_start: f32,
        delta_pos: Option<&[f32]>,
        stream: *mut c_void,
    ) -> Result<(), ZeroCopyError> {
        unsafe {
            self.materialize_gist_to_kv_cache_raw_on_stream(
                kv.layer_k_ptrs,
                kv.layer_v_ptrs,
                kv.attn_bias_raw(),
                kv.layout,
                dst_slot_start,
                dst_pos_start,
                delta_pos,
                stream,
            )
        }
        .map_err(|code| ZeroCopyError::RuntimeCode {
            backend: B::NAME,
            code,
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
        unsafe {
            self.shift_window_in_kv_cache_on_stream(
                kv.layer_k_ptrs,
                kv.layer_v_ptrs,
                kv.layout,
                src_slot_start,
                dst_slot_start,
                count,
                delta_pos,
                stream,
            )
        }
        .map_err(|code| ZeroCopyError::RuntimeCode {
            backend: B::NAME,
            code,
        })
    }

    unsafe fn step_on_stream(
        &mut self,
        kv: &KvCacheView<'_>,
        step: &ZeroCopyStep,
        stream: *mut c_void,
    ) -> Result<(u64, usize), ZeroCopyError> {
        unsafe {
            if !self.cfg.mode.uses_gist_field() {
                self.shift_window_on_stream(
                    kv,
                    step.window_src_slot,
                    step.window_dst_slot,
                    step.window_count,
                    step.window_delta_pos,
                    stream,
                )?;
                return Ok((0, 0));
            }
            let mut total_merges = 0u64;
            let mut done = 0usize;
            while done < step.evict_count {
                let headroom = self.max_wells.saturating_sub(self.num_wells);
                if headroom == 0 {
                    total_merges += self.compact_on_stream(step.focus_topic, stream)?;
                }
                let room = self.max_wells.saturating_sub(self.num_wells);
                if room == 0 {
                    return Err(ZeroCopyError::InvalidConfig(
                        "gist_cap leaves zero headroom for zero-copy ingest",
                    ));
                }
                let take = (step.evict_count - done).min(room);
                self.ingest_on_stream(
                    kv,
                    step.evict_slot_start + done,
                    take,
                    step.evict_stored_pos_start + done as f32,
                    None,
                    step.evict_true_pos_start + done as u64,
                    stream,
                )?;
                total_merges += self.compact_on_stream(step.focus_topic, stream)?;
                done += take;
            }
            self.shift_window_on_stream(
                kv,
                step.window_src_slot,
                step.window_dst_slot,
                step.window_count,
                step.window_delta_pos,
                stream,
            )?;
            if self.num_wells > 0 {
                self.materialize_gist_on_stream(
                    kv,
                    step.gist_dst_slot,
                    step.gist_dst_pos_start,
                    None,
                    stream,
                )?;
            }
            Ok((total_merges, self.num_wells))
        }
    }
}
