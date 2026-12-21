//! C99 ABI (`libnarmer.a` / `libnarmer.so`) matching `include/narmer.h`.
//!
//! Designed for zero-friction integration with Zig (`@cImport`), C, and C++ inference engines.

use std::ffi::{CStr, CString};
use std::io;
use std::os::raw::{c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::slice;

#[inline]
fn ffi_guard(f: impl FnOnce() -> NmStatus) -> NmStatus {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(NmStatus::ErrConfig)
}

use narmer_core::{
    NarmerConfig, NarmerSession, OperatingMode, RecordRole, RehydrateJob, RehydratedToken,
    Rehydrator, ResidencyTier, RopeLayout,
};
use narmer_core::orbital::{chunk_document_with_breadcrumbs, profile_structured_document};

/// Status codes returned by all `nm_*` C API functions.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NmStatus {
    Ok = 0,
    ErrNull = -1,
    ErrConfig = -2,
    ErrIo = -3,
    ErrUtf8 = -4,
    ErrRange = -5,
    ErrBufferTooSmall = -6,
}

/// Opaque session handle for C callers.
pub struct NmSession {
    inner: NarmerSession,
}

/// C-compatible configuration struct matching `NmConfig` in `include/narmer.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NmConfig {
    pub mode: u32,
    pub num_global_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_layout: u32,
    pub rope_theta: f32,
    pub rope_scale: f32,

    pub anchor_cap: usize,
    pub frame_span: usize,
    pub gist_cap: usize,
    pub recalled_cap: usize,
    pub bridge_cap: usize,
    pub window_cap: usize,

    pub lambda_mass: f32,
    pub lambda_read: f32,
    pub lambda_topic: f32,
    pub lambda_focus: f32,
    pub mass_bias_alpha: f32,
    pub mass_bias_max: f32,
    pub read_ema_decay: f32,
    pub sharpness_mass_ratio: f32,
    pub monopoly_ema_threshold: f32,
    pub monopoly_max_steps: u32,

    pub num_topics: usize,
    pub topic_ema_alpha: f32,

    pub orbital_ram_budget_bytes: usize,
    pub orbital_disk_budget_bytes: usize,
    pub surprisal_mean_threshold: f32,
    pub surprisal_peak_threshold: f32,
    pub prev_span_max_chars: usize,
    pub recall_max_hops: usize,
    pub recall_max_records: usize,
    pub long_doc_min_tokens: usize,
    pub freq_sketch_capacity: usize,

    pub recall_rrf_k: f32,
    pub recall_lexical_weight: f32,
    pub recall_semantic_weight: f32,
    pub recall_min_semantic_cosine: f32,
    pub recall_mmr_lambda: f32,
    pub orbital_store_all: bool,
    pub recall_context_turns: usize,
    pub recall_kv_cache_cap: usize,

    pub gist_residency: u32,
    pub orbital_residency: u32,
    pub gist_spill_bf16: bool,
}

impl From<&NarmerConfig> for NmConfig {
    fn from(c: &NarmerConfig) -> Self {
        Self {
            mode: c.mode as u32,
            num_global_layers: c.num_global_layers,
            num_kv_heads: c.num_kv_heads,
            head_dim: c.head_dim,
            rotary_dim: c.rotary_dim,
            rope_layout: c.rope_layout as u32,
            rope_theta: c.rope_theta,
            rope_scale: c.rope_scale,
            anchor_cap: c.anchor_cap,
            frame_span: c.frame_span,
            gist_cap: c.gist_cap,
            recalled_cap: c.recalled_cap,
            bridge_cap: c.bridge_cap,
            window_cap: c.window_cap,
            lambda_mass: c.lambda_mass,
            lambda_read: c.lambda_read,
            lambda_topic: c.lambda_topic,
            lambda_focus: c.lambda_focus,
            mass_bias_alpha: c.mass_bias_alpha,
            mass_bias_max: c.mass_bias_max,
            read_ema_decay: c.read_ema_decay,
            sharpness_mass_ratio: c.sharpness_mass_ratio,
            monopoly_ema_threshold: c.monopoly_ema_threshold,
            monopoly_max_steps: c.monopoly_max_steps,
            num_topics: c.num_topics,
            topic_ema_alpha: c.topic_ema_alpha,
            orbital_ram_budget_bytes: c.orbital_ram_budget_bytes,
            orbital_disk_budget_bytes: c.orbital_disk_budget_bytes,
            surprisal_mean_threshold: c.surprisal_mean_threshold,
            surprisal_peak_threshold: c.surprisal_peak_threshold,
            prev_span_max_chars: c.prev_span_max_chars,
            recall_max_hops: c.recall_max_hops,
            recall_max_records: c.recall_max_records,
            long_doc_min_tokens: c.long_doc_min_tokens,
            freq_sketch_capacity: c.freq_sketch_capacity,
            recall_rrf_k: c.recall_rrf_k,
            recall_lexical_weight: c.recall_lexical_weight,
            recall_semantic_weight: c.recall_semantic_weight,
            recall_min_semantic_cosine: c.recall_min_semantic_cosine,
            recall_mmr_lambda: c.recall_mmr_lambda,
            orbital_store_all: c.orbital_store_all,
            recall_context_turns: c.recall_context_turns,
            recall_kv_cache_cap: c.recall_kv_cache_cap,
            gist_residency: c.gist_residency as u32,
            orbital_residency: c.orbital_residency as u32,
            gist_spill_bf16: c.gist_spill_bf16,
        }
    }
}

impl TryFrom<&NmConfig> for NarmerConfig {
    type Error = NmStatus;

    fn try_from(c: &NmConfig) -> Result<Self, Self::Error> {
        let mode = match c.mode {
            0 => OperatingMode::FieldAndOrbital,
            1 => OperatingMode::FieldOnly,
            2 => OperatingMode::StreamingBaseline,
            3 => OperatingMode::StreamingAndOrbital,
            _ => return Err(NmStatus::ErrConfig),
        };
        let rope_layout = match c.rope_layout {
            0 => RopeLayout::RotateHalf,
            1 => RopeLayout::Interleaved,
            2 => RopeLayout::ProportionalHalf,
            _ => return Err(NmStatus::ErrConfig),
        };
        let gist_residency = match c.gist_residency {
            0 => ResidencyTier::Gpu,
            1 => ResidencyTier::Sysmem,
            2 => ResidencyTier::Nvme,
            _ => return Err(NmStatus::ErrConfig),
        };
        let orbital_residency = match c.orbital_residency {
            0 => ResidencyTier::Gpu,
            1 => ResidencyTier::Sysmem,
            2 => ResidencyTier::Nvme,
            _ => return Err(NmStatus::ErrConfig),
        };
        Ok(Self {
            mode,
            num_global_layers: c.num_global_layers,
            num_kv_heads: c.num_kv_heads,
            head_dim: c.head_dim,
            rotary_dim: c.rotary_dim,
            rope_layout,
            rope_theta: c.rope_theta,
            rope_scale: c.rope_scale,
            custom_inv_freq: None,
            anchor_cap: c.anchor_cap,
            frame_span: c.frame_span,
            gist_cap: c.gist_cap,
            recalled_cap: c.recalled_cap,
            bridge_cap: c.bridge_cap,
            window_cap: c.window_cap,
            lambda_mass: c.lambda_mass,
            lambda_read: c.lambda_read,
            lambda_topic: c.lambda_topic,
            lambda_focus: c.lambda_focus,
            mass_bias_alpha: c.mass_bias_alpha,
            mass_bias_max: c.mass_bias_max,
            read_ema_decay: c.read_ema_decay,
            sharpness_mass_ratio: c.sharpness_mass_ratio,
            monopoly_ema_threshold: c.monopoly_ema_threshold,
            monopoly_max_steps: c.monopoly_max_steps,
            num_topics: c.num_topics,
            topic_ema_alpha: c.topic_ema_alpha,
            orbital_ram_budget_bytes: c.orbital_ram_budget_bytes,
            orbital_disk_budget_bytes: c.orbital_disk_budget_bytes,
            surprisal_mean_threshold: c.surprisal_mean_threshold,
            surprisal_peak_threshold: c.surprisal_peak_threshold,
            prev_span_max_chars: c.prev_span_max_chars,
            recall_max_hops: c.recall_max_hops,
            recall_max_records: c.recall_max_records,
            long_doc_min_tokens: c.long_doc_min_tokens,
            freq_sketch_capacity: c.freq_sketch_capacity,
            recall_rrf_k: c.recall_rrf_k,
            recall_lexical_weight: c.recall_lexical_weight,
            recall_semantic_weight: c.recall_semantic_weight,
            recall_min_semantic_cosine: c.recall_min_semantic_cosine,
            recall_mmr_lambda: c.recall_mmr_lambda,
            orbital_store_all: c.orbital_store_all,
            recall_context_turns: c.recall_context_turns,
            recall_kv_cache_cap: c.recall_kv_cache_cap,
            gist_residency,
            orbital_residency,
            gist_spill_bf16: c.gist_spill_bf16,
            ..Self::default()
        })
    }
}

/// Frame metadata filled by `nm_session_materialize_head`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NmFrameMeta {
    pub total_slots: usize,
    pub gist_offset: usize,
    pub gist_count: usize,
    pub query_pos: f32,
    pub gist_far: f32,
    pub gist_near: f32,
    pub recalled_start: f32,
    pub bridge_start: f32,
    pub window_start: f32,
}

/// Turn preparation summary returned by `nm_session_begin_turn`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NmTurnPrep {
    pub recalled_records: usize,
    pub rehydrated_tokens: usize,
    pub is_long_document: bool,
}

/// Diagnostic recall-confidence signal matching `NmRecallConfidence` in `include/narmer.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NmRecallConfidence {
    pub stem_terms: usize,
    pub oov_stem_terms: usize,
    pub rare_matched_stem_terms: usize,
    pub peak_dense_cos: f32,
    pub needs_query_expansion: bool,
}

/// Session telemetry matching `NmStats` in `include/narmer.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NmStats {
    pub true_len: u64,
    pub turns: u64,
    pub field_resident_bytes_fp16: usize,
    pub gist_spill_bytes: u64,
    pub gist_spilled: bool,
    pub orbital_ram_bytes: usize,
    pub orbital_hot_payload_bytes: usize,
    pub orbital_disk_bytes: u64,
    pub orbital_records: usize,
    pub orbital_evicted_records: u64,
    pub total_merges: u64,
    pub last_recalled_records: usize,
    pub last_recalled_tokens: usize,
    pub rehydrate_cache_hits: u64,
}

/// Callback invoked for each breadcrumb-framed chunk emitted by `nm_chunk_document_with_breadcrumbs`.
pub type NmChunkCallback = extern "C" fn(
    user_ctx: *mut c_void,
    chunk_utf8: *const c_char,
    chunk_len: usize,
) -> i32;

/// Token emission callback invoked by a C rehydrator to push one rehydrated token into the session.
pub type NmEmitTokenFn = extern "C" fn(
    emitter_ctx: *mut c_void,
    k_post: *const f32,
    v: *const f32,
    rehydrate_pos: f32,
) -> i32;

/// Engine-provided C callback for contextual second-context KV rehydration.
pub type NmRehydrateCallback = extern "C" fn(
    user_ctx: *mut c_void,
    record_id: u64,
    prev_span_utf8: *const c_char,
    statement_utf8: *const c_char,
    true_pos: u64,
    timestamp_day: i32,
    emit_token: NmEmitTokenFn,
    emitter_ctx: *mut c_void,
) -> i32;

struct CEmitterState {
    kv_len: usize,
    tokens: Vec<RehydratedToken>,
}

extern "C" fn c_emit_token(
    emitter_ctx: *mut c_void,
    k_post: *const f32,
    v: *const f32,
    rehydrate_pos: f32,
) -> i32 {
    if emitter_ctx.is_null() || k_post.is_null() || v.is_null() {
        return NmStatus::ErrNull as i32;
    }
    // SAFETY: `emitter_ctx` points to `CEmitterState` owned on the stack of `CRehydrator::rehydrate`.
    let state = unsafe { &mut *(emitter_ctx as *mut CEmitterState) };
    let k = unsafe { slice::from_raw_parts(k_post, state.kv_len) };
    let val = unsafe { slice::from_raw_parts(v, state.kv_len) };
    state.tokens.push(RehydratedToken {
        k_post: k.to_vec(),
        v: val.to_vec(),
        rehydrate_pos,
    });
    NmStatus::Ok as i32
}

struct CRehydrator {
    cb: NmRehydrateCallback,
    user_ctx: *mut c_void,
    kv_len: usize,
}

impl Rehydrator for CRehydrator {
    fn rehydrate(&mut self, job: &RehydrateJob) -> io::Result<Vec<RehydratedToken>> {
        let prev = CString::new(job.prev_span.as_str())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let stmt = CString::new(job.statement.as_str())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let mut state = CEmitterState {
            kv_len: self.kv_len,
            tokens: Vec::new(),
        };
        let rc = (self.cb)(
            self.user_ctx,
            job.record_id,
            prev.as_ptr(),
            stmt.as_ptr(),
            job.true_pos,
            job.timestamp_day,
            c_emit_token,
            (&mut state as *mut CEmitterState).cast::<c_void>(),
        );
        if rc != NmStatus::Ok as i32 {
            return Err(io::Error::other(format!(
                "rehydrate callback returned {rc}"
            )));
        }
        Ok(state.tokens)
    }
}

/// Fills `out` with default configuration values.
///
/// # Safety
/// `out` must be a valid, aligned, non-null pointer to writable `NmConfig` memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_config_default(out: *mut NmConfig) -> NmStatus {
    if out.is_null() {
        return NmStatus::ErrNull;
    }
    let def = NarmerConfig::default();
    unsafe {
        *out = NmConfig::from(&def);
    }
    NmStatus::Ok
}

/// Validates `cfg` and writes the minimum host KV slot capacity required for `anchor_cap` plus
/// all active sub-caps (`anchor + active_gist + active_recalled + bridge + window + 1`) to `out_slots`.
///
/// # Safety
/// `cfg` and `out_slots` must be valid, aligned, non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_config_min_frame_slots(
    cfg: *const NmConfig,
    out_slots: *mut usize,
) -> NmStatus {
    ffi_guard(|| {
        if cfg.is_null() || out_slots.is_null() {
            return NmStatus::ErrNull;
        }
        let rust_cfg = match NarmerConfig::try_from(unsafe { &*cfg }) {
            Ok(c) => c,
            Err(status) => return status,
        };
        if rust_cfg.validate().is_err() {
            return NmStatus::ErrConfig;
        }
        unsafe {
            *out_slots = rust_cfg.min_frame_slots();
        }
        NmStatus::Ok
    })
}

/// Validates `cfg` and asserts that a host engine's allocated KV buffer (`frame_ctx` slots)
/// is large enough to hold `anchor_cap` plus all active sub-caps without silent truncation.
///
/// # Safety
/// `cfg` must be a valid, aligned, non-null pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_config_validate_frame_ctx(
    cfg: *const NmConfig,
    frame_ctx: usize,
) -> NmStatus {
    ffi_guard(|| {
        if cfg.is_null() {
            return NmStatus::ErrNull;
        }
        let rust_cfg = match NarmerConfig::try_from(unsafe { &*cfg }) {
            Ok(c) => c,
            Err(status) => return status,
        };
        if rust_cfg.validate_host_frame_ctx(frame_ctx).is_err() {
            return NmStatus::ErrConfig;
        }
        NmStatus::Ok
    })
}

/// Creates a new `NmSession`. `spill_path_utf8` may be null for in-RAM-only orbital storage.
///
/// # Safety
/// `cfg` and `out` must be valid, aligned, non-null pointers. When non-null, `spill_path_utf8`
/// must point to a NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_create(
    cfg: *const NmConfig,
    spill_path_utf8: *const c_char,
    out: *mut *mut NmSession,
) -> NmStatus {
    unsafe { nm_session_create_with_inv_freq(cfg, std::ptr::null(), 0, spill_path_utf8, out) }
}

/// Creates a new `NmSession` with an optional explicit RoPE inverse-frequency table
/// (`custom_inv_freq_len == rotary_dim / 2`, for YaRN/NTK/Gemma4 models).
///
/// # Safety
/// `cfg` and `out` must be valid, aligned, non-null pointers. When `custom_inv_freq_len > 0`,
/// `custom_inv_freq` must point to at least `custom_inv_freq_len` floats. When non-null,
/// `spill_path_utf8` must point to a NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_create_with_inv_freq(
    cfg: *const NmConfig,
    custom_inv_freq: *const f32,
    custom_inv_freq_len: usize,
    spill_path_utf8: *const c_char,
    out: *mut *mut NmSession,
) -> NmStatus {
    if cfg.is_null() || out.is_null() || (custom_inv_freq_len > 0 && custom_inv_freq.is_null()) {
        return NmStatus::ErrNull;
    }
    ffi_guard(|| {
        let mut rust_cfg = match NarmerConfig::try_from(unsafe { &*cfg }) {
            Ok(c) => c,
            Err(st) => return st,
        };
        if custom_inv_freq_len > 0 {
            rust_cfg.custom_inv_freq = Some(
                unsafe { slice::from_raw_parts(custom_inv_freq, custom_inv_freq_len) }.to_vec(),
            );
        }
        let path_str = if spill_path_utf8.is_null() {
            None
        } else {
            match unsafe { CStr::from_ptr(spill_path_utf8) }.to_str() {
                Ok(s) if !s.is_empty() => Some(s),
                Ok(_) => None,
                Err(_) => return NmStatus::ErrUtf8,
            }
        };
        match NarmerSession::new(rust_cfg, path_str.map(Path::new)) {
            Ok(inner) => {
                let boxed = Box::new(NmSession { inner });
                unsafe {
                    *out = Box::into_raw(boxed);
                }
                NmStatus::Ok
            }
            Err(narmer_core::SessionInitError::Config(_)) => NmStatus::ErrConfig,
            Err(narmer_core::SessionInitError::Io(_)) => NmStatus::ErrIo,
        }
    })
}

/// Destroys a `NmSession` previously created by `nm_session_create`.
///
/// # Safety
/// `session` must either be null or a live pointer returned by `nm_session_create` that has not
/// already been destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_destroy(session: *mut NmSession) {
    if !session.is_null() {
        unsafe {
            drop(Box::from_raw(session));
        }
    }
}

/// Registers attention-sink token IDs to filter during bridge absorption.
///
/// # Safety
/// `session` must be a valid mutable pointer from `nm_session_create`. When `count > 0`, `ids`
/// must point to at least `count` initialized `u32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_register_sinks(
    session: *mut NmSession,
    ids: *const u32,
    count: usize,
) -> NmStatus {
    if session.is_null() || (count > 0 && ids.is_null()) {
        return NmStatus::ErrNull;
    }
    let s = unsafe { &mut *session };
    if count > 0 {
        let slice_ids = unsafe { slice::from_raw_parts(ids, count) };
        s.inner.register_sink_tokens(slice_ids);
    }
    NmStatus::Ok
}

/// Pushes one exact anchor token across all managed global layers and KV heads.
///
/// # Safety
/// `session` must be valid; `k_post` and `v` must each point to `num_global_layers * num_kv_heads * head_dim` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_push_anchor(
    session: *mut NmSession,
    k_post: *const f32,
    v: *const f32,
    stored_pos: f32,
) -> NmStatus {
    if session.is_null() || k_post.is_null() || v.is_null() {
        return NmStatus::ErrNull;
    }
    let s = unsafe { &mut *session };
    let cfg = s.inner.config();
    let Some(len) = cfg
        .num_global_layers
        .checked_mul(cfg.num_kv_heads)
        .and_then(|v| v.checked_mul(cfg.head_dim))
    else {
        return NmStatus::ErrRange;
    };
    let k = unsafe { slice::from_raw_parts(k_post, len) };
    let val = unsafe { slice::from_raw_parts(v, len) };
    s.inner.push_anchor_token(k, val, stored_pos);
    NmStatus::Ok
}

/// Pushes one prefill/decode token across all managed global layers and KV heads.
///
/// # Safety
/// `session` must be valid; `k_post` and `v` must each point to `num_global_layers * num_kv_heads * head_dim` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_push_token(
    session: *mut NmSession,
    k_post: *const f32,
    v: *const f32,
    stored_pos: f32,
    token_id: u32,
) -> NmStatus {
    if session.is_null() || k_post.is_null() || v.is_null() {
        return NmStatus::ErrNull;
    }
    let s = unsafe { &mut *session };
    let cfg = s.inner.config();
    let Some(len) = cfg
        .num_global_layers
        .checked_mul(cfg.num_kv_heads)
        .and_then(|v| v.checked_mul(cfg.head_dim))
    else {
        return NmStatus::ErrRange;
    };
    let k = unsafe { slice::from_raw_parts(k_post, len) };
    let val = unsafe { slice::from_raw_parts(v, len) };
    s.inner.push_token(k, val, stored_pos, token_id);
    NmStatus::Ok
}

/// Feeds a batch of `count` tokens directly from per-layer contiguous planar buffers
/// (`layer_ks[l]` and `layer_vs[l]` each have `count * num_kv_heads * head_dim` floats).
///
/// # Safety
/// `session`, `layer_ks`, `layer_vs`, `stored_positions`, and `token_ids` must be valid non-null
/// pointers when `count > 0`. Each `layer_ks[l]` / `layer_vs[l]` (`0 <= l < num_global_layers`)
/// must point to `count * num_kv_heads * head_dim` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_push_token_batch_planar(
    session: *mut NmSession,
    layer_ks: *const *const f32,
    layer_vs: *const *const f32,
    stored_positions: *const f32,
    token_ids: *const u32,
    count: usize,
) -> NmStatus {
    if session.is_null() {
        return NmStatus::ErrNull;
    }
    if count == 0 {
        return NmStatus::Ok;
    }
    if layer_ks.is_null() || layer_vs.is_null() || stored_positions.is_null() || token_ids.is_null()
    {
        return NmStatus::ErrNull;
    }
    ffi_guard(|| {
        let s = unsafe { &mut *session };
        let cfg = s.inner.config();
        let num_layers = cfg.num_global_layers;
        let Some(elems_per_layer) = count
            .checked_mul(cfg.num_kv_heads)
            .and_then(|v| v.checked_mul(cfg.head_dim))
        else {
            return NmStatus::ErrRange;
        };

        let k_ptrs = unsafe { slice::from_raw_parts(layer_ks, num_layers) };
        let v_ptrs = unsafe { slice::from_raw_parts(layer_vs, num_layers) };
        let mut k_slices = Vec::with_capacity(num_layers);
        let mut v_slices = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            if k_ptrs[l].is_null() || v_ptrs[l].is_null() {
                return NmStatus::ErrNull;
            }
            k_slices.push(unsafe { slice::from_raw_parts(k_ptrs[l], elems_per_layer) });
            v_slices.push(unsafe { slice::from_raw_parts(v_ptrs[l], elems_per_layer) });
        }
        let pos_slice = unsafe { slice::from_raw_parts(stored_positions, count) };
        let tok_slice = unsafe { slice::from_raw_parts(token_ids, count) };
        s.inner
            .push_token_batch_planar(&k_slices, &v_slices, pos_slice, tok_slice);
        NmStatus::Ok
    })
}

/// Flushes pending bridge batches into gist wells across all layers and heads.
///
/// # Safety
/// `session` must be a valid mutable pointer from `nm_session_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_flush_bridges(session: *mut NmSession) -> NmStatus {
    if session.is_null() {
        return NmStatus::ErrNull;
    }
    ffi_guard(|| {
        unsafe { &mut *session }.inner.flush_bridges();
        NmStatus::Ok
    })
}

/// Prepares a user turn: clears recalled pool, runs orbital selection, and invokes `cb` (if non-null).
///
/// # Safety
/// `session` and `out` must be valid pointers, and `user_text_utf8` must be a NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_begin_turn(
    session: *mut NmSession,
    user_text_utf8: *const c_char,
    cb: Option<NmRehydrateCallback>,
    user_ctx: *mut c_void,
    out: *mut NmTurnPrep,
) -> NmStatus {
    unsafe {
        nm_session_begin_turn_with_embedding(
            session,
            user_text_utf8,
            std::ptr::null(),
            0,
            cb,
            user_ctx,
            out,
        )
    }
}

/// Hybrid variant of `nm_session_begin_turn` fusing an optional dense query embedding with BM25 via RRF.
///
/// # Safety
/// `session` and `out` must be valid pointers, `user_text_utf8` must be a NUL-terminated UTF-8 C string,
/// and when `embedding_dim > 0`, `query_embedding` must point to `embedding_dim` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_begin_turn_with_embedding(
    session: *mut NmSession,
    user_text_utf8: *const c_char,
    query_embedding: *const f32,
    embedding_dim: usize,
    cb: Option<NmRehydrateCallback>,
    user_ctx: *mut c_void,
    out: *mut NmTurnPrep,
) -> NmStatus {
    if session.is_null()
        || user_text_utf8.is_null()
        || out.is_null()
        || (embedding_dim > 0 && query_embedding.is_null())
    {
        return NmStatus::ErrNull;
    }
    let text = match unsafe { CStr::from_ptr(user_text_utf8) }.to_str() {
        Ok(t) => t,
        Err(_) => return NmStatus::ErrUtf8,
    };
    let q_emb = if embedding_dim > 0 {
        Some(unsafe { slice::from_raw_parts(query_embedding, embedding_dim) })
    } else {
        None
    };
    let s = unsafe { &mut *session };
    let kv_len = {
        let cfg = s.inner.config();
        match cfg
            .num_global_layers
            .checked_mul(cfg.num_kv_heads)
            .and_then(|h| h.checked_mul(cfg.head_dim))
        {
            Some(v) => v,
            None => return NmStatus::ErrConfig,
        }
    };

    let mut c_reh = cb.map(|f| CRehydrator {
        cb: f,
        user_ctx,
        kv_len,
    });
    let reh_opt: Option<&mut dyn Rehydrator> = c_reh.as_mut().map(|r| r as &mut dyn Rehydrator);
    match s.inner.begin_user_turn_with_embedding(text, q_emb, reh_opt) {
        Ok(prep) => {
            unsafe {
                *out = NmTurnPrep {
                    recalled_records: prep.recalled_jobs.len(),
                    rehydrated_tokens: prep.rehydrated_tokens,
                    is_long_document: prep.long_doc_split.is_some(),
                };
            }
            NmStatus::Ok
        }
        Err(_) => NmStatus::ErrIo,
    }
}

/// Evaluates whether a query is lexically and semantically under-grounded against the current
/// orbital store (e.g. indirect multi-hop queries whose key concepts do not appear verbatim in
/// the corpus and have weak dense cosine similarity `< 0.55`).
///
/// Pass `query_embedding = NULL` / `embedding_dim = 0` when no dense embedding is available.
///
/// # Safety
/// `session`, `query_text_utf8`, and `out` must be valid non-null pointers, and any non-null
/// `query_embedding` must be valid for `embedding_dim` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_recall_confidence(
    session: *const NmSession,
    query_text_utf8: *const c_char,
    query_embedding: *const f32,
    embedding_dim: usize,
    out: *mut NmRecallConfidence,
) -> NmStatus {
    if session.is_null() || query_text_utf8.is_null() || out.is_null() {
        return NmStatus::ErrNull;
    }
    ffi_guard(|| {
        let s = unsafe { &*session };
        let Ok(text) = unsafe { CStr::from_ptr(query_text_utf8) }.to_str() else {
            return NmStatus::ErrUtf8;
        };
        let mut q_embs: [(&[f32], f32); 1] = [(&[], 1.0)];
        let q_slice: &[(&[f32], f32)] = if !query_embedding.is_null() && embedding_dim > 0 {
            q_embs[0] = (
                unsafe { slice::from_raw_parts(query_embedding, embedding_dim) },
                1.0,
            );
            &q_embs[..1]
        } else {
            &[]
        };
        let c = s.inner.recall_confidence(text, q_slice);
        unsafe {
            *out = NmRecallConfidence {
                stem_terms: c.stem_terms,
                oov_stem_terms: c.oov_stem_terms,
                rare_matched_stem_terms: c.rare_matched_stem_terms,
                peak_dense_cos: c.peak_dense_cos,
                needs_query_expansion: c.needs_query_expansion,
            };
        }
        NmStatus::Ok
    })
}

/// Clears the cross-turn rehydrated KV cache on `session`.
///
/// # Safety
/// `session` must be a valid mutable pointer from `nm_session_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_clear_rehydrate_cache(session: *mut NmSession) -> NmStatus {
    if session.is_null() {
        return NmStatus::ErrNull;
    }
    unsafe { &mut *session }.inner.clear_rehydrate_cache();
    NmStatus::Ok
}

/// Commits user turn statements passing surprisal/factual gates to orbital memory and enforces RAM budget.
///
/// # Safety
/// `session` must be valid, `turn_text_utf8` must be a NUL-terminated UTF-8 C string, and any non-null
/// `surprisals` / `out_stored` pointers must be valid for `surprisal_len` floats / 1 `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_commit_turn_memory(
    session: *mut NmSession,
    turn_text_utf8: *const c_char,
    turn_start_true_pos: u64,
    timestamp_day: i32,
    surprisals: *const f32,
    surprisal_len: usize,
    emit_freq_summary: bool,
    out_stored: *mut usize,
) -> NmStatus {
    unsafe {
        nm_session_commit_turn_memory_with_role(
            session,
            turn_text_utf8,
            RecordRole::User as u32,
            turn_start_true_pos,
            timestamp_day,
            surprisals,
            surprisal_len,
            emit_freq_summary,
            out_stored,
        )
    }
}

/// Commits statements tagged with an explicit `role` (`NM_ROLE_*`) to orbital memory.
///
/// # Safety
/// `session` must be valid, `turn_text_utf8` must be a NUL-terminated UTF-8 C string, and any non-null
/// `surprisals` / `out_stored` pointers must be valid for `surprisal_len` floats / 1 `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_commit_turn_memory_with_role(
    session: *mut NmSession,
    turn_text_utf8: *const c_char,
    role: u32,
    turn_start_true_pos: u64,
    timestamp_day: i32,
    surprisals: *const f32,
    surprisal_len: usize,
    emit_freq_summary: bool,
    out_stored: *mut usize,
) -> NmStatus {
    if session.is_null() || turn_text_utf8.is_null() {
        return NmStatus::ErrNull;
    }
    let Some(parsed_role) = u8::try_from(role).ok().and_then(RecordRole::from_u8) else {
        return NmStatus::ErrConfig;
    };
    let text = match unsafe { CStr::from_ptr(turn_text_utf8) }.to_str() {
        Ok(t) => t,
        Err(_) => return NmStatus::ErrUtf8,
    };
    let s = unsafe { &mut *session };
    let nlls = if !surprisals.is_null() && surprisal_len > 0 {
        Some(unsafe { slice::from_raw_parts(surprisals, surprisal_len) })
    } else {
        None
    };
    match s.inner.commit_turn_memory_with_role(
        text,
        parsed_role,
        turn_start_true_pos,
        timestamp_day,
        nlls,
        emit_freq_summary,
    ) {
        Ok(stored) => {
            if !out_stored.is_null() {
                unsafe {
                    *out_stored = stored;
                }
            }
            NmStatus::Ok
        }
        Err(_) => NmStatus::ErrIo,
    }
}

/// Indexes one pre-chunked document passage directly into Tier 2 orbital memory with optional embedding.
///
/// # Safety
/// `session` and `text_utf8` must be valid non-null pointers. `prev_span_utf8` and `out_record_id`
/// may be null. When `embedding_dim > 0`, `embedding` must point to `embedding_dim` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_commit_passage(
    session: *mut NmSession,
    text_utf8: *const c_char,
    prev_span_utf8: *const c_char,
    true_pos: u64,
    timestamp_day: i32,
    embedding: *const f32,
    embedding_dim: usize,
    out_record_id: *mut u64,
) -> NmStatus {
    if session.is_null()
        || text_utf8.is_null()
        || (embedding_dim > 0 && embedding.is_null())
    {
        return NmStatus::ErrNull;
    }
    let text = match unsafe { CStr::from_ptr(text_utf8) }.to_str() {
        Ok(t) => t,
        Err(_) => return NmStatus::ErrUtf8,
    };
    let prev = if prev_span_utf8.is_null() {
        ""
    } else {
        match unsafe { CStr::from_ptr(prev_span_utf8) }.to_str() {
            Ok(p) => p,
            Err(_) => return NmStatus::ErrUtf8,
        }
    };
    let emb = if embedding_dim > 0 {
        Some(unsafe { slice::from_raw_parts(embedding, embedding_dim) })
    } else {
        None
    };
    let s = unsafe { &mut *session };
    match s
        .inner
        .commit_passage(text, prev, true_pos, timestamp_day, emb)
    {
        Ok(opt_id) => {
            if !out_record_id.is_null() {
                unsafe {
                    *out_record_id = opt_id.unwrap_or(u64::MAX);
                }
            }
            NmStatus::Ok
        }
        Err(_) => NmStatus::ErrIo,
    }
}

/// Indexes a whole-document summary or structured-data profile (`is_summary = true`) into Tier 2.
///
/// # Safety
/// `session` and `text_utf8` must be valid non-null pointers. `out_record_id` may be null.
/// When `embedding_dim > 0`, `embedding` must point to `embedding_dim` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_commit_summary(
    session: *mut NmSession,
    text_utf8: *const c_char,
    true_pos: u64,
    timestamp_day: i32,
    embedding: *const f32,
    embedding_dim: usize,
    out_record_id: *mut u64,
) -> NmStatus {
    if session.is_null()
        || text_utf8.is_null()
        || (embedding_dim > 0 && embedding.is_null())
    {
        return NmStatus::ErrNull;
    }
    let text = match unsafe { CStr::from_ptr(text_utf8) }.to_str() {
        Ok(t) => t,
        Err(_) => return NmStatus::ErrUtf8,
    };
    let emb = if embedding_dim > 0 {
        Some(unsafe { slice::from_raw_parts(embedding, embedding_dim) })
    } else {
        None
    };
    let s = unsafe { &mut *session };
    match s.inner.commit_summary(text, true_pos, timestamp_day, emb) {
        Ok(opt_id) => {
            if !out_record_id.is_null() {
                unsafe {
                    *out_record_id = opt_id.unwrap_or(u64::MAX);
                }
            }
            NmStatus::Ok
        }
        Err(_) => NmStatus::ErrIo,
    }
}

/// Indexes one atomic tool/function JSON declaration (`NM_ROLE_TOOL_SCHEMA`) directly into Tier 2.
///
/// # Safety
/// `session` and `schema_json_utf8` must be valid non-null pointers. `name_utf8` and
/// `out_record_id` may be null. When `embedding_dim > 0`, `embedding` must point to
/// `embedding_dim` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_commit_tool_schema(
    session: *mut NmSession,
    name_utf8: *const c_char,
    schema_json_utf8: *const c_char,
    true_pos: u64,
    embedding: *const f32,
    embedding_dim: usize,
    out_record_id: *mut u64,
) -> NmStatus {
    if session.is_null()
        || schema_json_utf8.is_null()
        || (embedding_dim > 0 && embedding.is_null())
    {
        return NmStatus::ErrNull;
    }
    let name = if name_utf8.is_null() {
        ""
    } else {
        match unsafe { CStr::from_ptr(name_utf8) }.to_str() {
            Ok(t) => t,
            Err(_) => return NmStatus::ErrUtf8,
        }
    };
    let schema = match unsafe { CStr::from_ptr(schema_json_utf8) }.to_str() {
        Ok(t) => t,
        Err(_) => return NmStatus::ErrUtf8,
    };
    let emb = if embedding_dim > 0 {
        Some(unsafe { slice::from_raw_parts(embedding, embedding_dim) })
    } else {
        None
    };
    let s = unsafe { &mut *session };
    match s.inner.commit_tool_schema(name, schema, true_pos, emb) {
        Ok(opt_id) => {
            if !out_record_id.is_null() {
                unsafe {
                    *out_record_id = opt_id.unwrap_or(u64::MAX);
                }
            }
            NmStatus::Ok
        }
        Err(_) => NmStatus::ErrIo,
    }
}

/// Segments and indexes a spilled system/developer preamble (including `<tools>...</tools>` JSON
/// schemas and markdown instruction sections past `anchor_cap`) into Tier 2 for cold Turn-1 recall.
///
/// # Safety
/// `session` and `overflow_utf8` must be valid non-null pointers. `out_stored` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_commit_system_overflow(
    session: *mut NmSession,
    overflow_utf8: *const c_char,
    overflow_start_true_pos: u64,
    out_stored: *mut usize,
) -> NmStatus {
    if session.is_null() || overflow_utf8.is_null() {
        return NmStatus::ErrNull;
    }
    let text = match unsafe { CStr::from_ptr(overflow_utf8) }.to_str() {
        Ok(t) => t,
        Err(_) => return NmStatus::ErrUtf8,
    };
    let s = unsafe { &mut *session };
    match s.inner.commit_system_overflow(text, overflow_start_true_pos) {
        Ok(n) => {
            if !out_stored.is_null() {
                unsafe {
                    *out_stored = n;
                }
            }
            NmStatus::Ok
        }
        Err(_) => NmStatus::ErrIo,
    }
}

/// Copies the compact one-line-per-tool directory into `out_buf` (NUL-terminated) and writes
/// the byte length (excluding NUL) to `out_len` if non-null.
///
/// # Safety
/// `session` must be valid. If `out_buf` is non-null, it must have capacity for `out_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_tool_directory(
    session: *const NmSession,
    max_chars: usize,
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> NmStatus {
    if session.is_null() {
        return NmStatus::ErrNull;
    }
    let s = unsafe { &*session };
    let dir = s.inner.tool_directory(max_chars);
    let bytes = dir.as_bytes();
    if !out_len.is_null() {
        unsafe {
            *out_len = bytes.len();
        }
    }
    if !out_buf.is_null() {
        if out_cap == 0 {
            return NmStatus::ErrBufferTooSmall;
        }
        let copy_len = dir.floor_char_boundary(bytes.len().min(out_cap - 1));
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf.cast::<u8>(), copy_len);
            *out_buf.add(copy_len) = 0;
        }
        if out_cap < bytes.len() + 1 {
            return NmStatus::ErrBufferTooSmall;
        }
    }
    NmStatus::Ok
}

/// Materializes rotated K/V and additive attention biases for `(layer, kv_head)` into caller buffers.
///
/// # Safety
/// `session` and `out_meta` must be valid pointers. Any non-null output buffer (`out_k_frame`,
/// `out_v_frame`, `out_attn_bias`, `out_slot_kinds`) must have capacity for at least `max_slots` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_materialize_head(
    session: *const NmSession,
    layer: usize,
    kv_head: usize,
    out_k_frame: *mut f32,
    out_v_frame: *mut f32,
    out_attn_bias: *mut f32,
    out_slot_kinds: *mut u8,
    max_slots: usize,
    out_meta: *mut NmFrameMeta,
) -> NmStatus {
    if session.is_null() || out_meta.is_null() {
        return NmStatus::ErrNull;
    }
    ffi_guard(|| {
        let s = unsafe { &*session };
        if s.inner.field().is_gist_spilled() {
            return NmStatus::ErrIo;
        }
        let cfg = s.inner.config();
        if layer >= cfg.num_global_layers || kv_head >= cfg.num_kv_heads {
            return NmStatus::ErrRange;
        }
        let frame = s.inner.materialize_head(layer, kv_head);
        unsafe {
            *out_meta = NmFrameMeta {
                total_slots: frame.len,
                gist_offset: frame.gist_offset,
                gist_count: frame.gist_count,
                query_pos: frame.plan.query_pos,
                gist_far: frame.plan.gist_far,
                gist_near: frame.plan.gist_near,
                recalled_start: frame.plan.recalled_start,
                bridge_start: frame.plan.bridge_start,
                window_start: frame.plan.window_start,
            };
        }
        if frame.len > max_slots {
            return NmStatus::ErrBufferTooSmall;
        }
        if !out_k_frame.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    frame.k_frame.as_ptr(),
                    out_k_frame,
                    frame.k_frame.len(),
                );
            }
        }
        if !out_v_frame.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    frame.v_frame.as_ptr(),
                    out_v_frame,
                    frame.v_frame.len(),
                );
            }
        }
        if !out_attn_bias.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    frame.attn_bias.as_ptr(),
                    out_attn_bias,
                    frame.attn_bias.len(),
                );
            }
        }
        if !out_slot_kinds.is_null() {
            let dst = unsafe { slice::from_raw_parts_mut(out_slot_kinds, frame.len) };
            for (d, k) in dst.iter_mut().zip(frame.slot_kinds.iter()) {
                *d = *k as u8;
            }
        }
        NmStatus::Ok
    })
}

/// Materializes dense interleaved per-layer KV frames across all global layers in parallel.
///
/// Each `out_layer_ks[l]` and `out_layer_vs[l]` (`0 <= l < num_global_layers`) receives
/// `[slots * num_kv_heads * head_dim]` floats. Sets `*out_slots = slots`; returns
/// `NM_ERR_BUFFER_TOO_SMALL` if `slots > max_slots`.
///
/// # Safety
/// `session`, `out_layer_ks`, `out_layer_vs`, and `out_slots` must be valid non-null pointers.
/// Each per-layer output buffer must have capacity for at least `max_slots * num_kv_heads * head_dim` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_materialize_layers_dense_interleaved(
    session: *const NmSession,
    out_layer_ks: *const *mut f32,
    out_layer_vs: *const *mut f32,
    max_slots: usize,
    out_slots: *mut usize,
) -> NmStatus {
    if session.is_null() || out_slots.is_null() {
        return NmStatus::ErrNull;
    }
    ffi_guard(|| {
        let s = unsafe { &*session };
        if s.inner.field().is_gist_spilled() {
            return NmStatus::ErrIo;
        }
        let (slots, ks, vs) = s.inner.materialize_layers_dense_interleaved();
        unsafe {
            *out_slots = slots;
        }
        if slots > max_slots {
            return NmStatus::ErrBufferTooSmall;
        }
        let num_layers = ks.len();
        if slots == 0 || num_layers == 0 {
            return NmStatus::Ok;
        }
        if out_layer_ks.is_null() || out_layer_vs.is_null() {
            return NmStatus::ErrNull;
        }
        let k_ptrs = unsafe { slice::from_raw_parts(out_layer_ks, num_layers) };
        let v_ptrs = unsafe { slice::from_raw_parts(out_layer_vs, num_layers) };
        for l in 0..num_layers {
            if !k_ptrs[l].is_null() {
                unsafe {
                    std::ptr::copy_nonoverlapping(ks[l].as_ptr(), k_ptrs[l], ks[l].len());
                }
            }
            if !v_ptrs[l].is_null() {
                unsafe {
                    std::ptr::copy_nonoverlapping(vs[l].as_ptr(), v_ptrs[l], vs[l].len());
                }
            }
        }
        NmStatus::Ok
    })
}

/// Reports per-gist-well attention weights for `(layer, kv_head)`.
///
/// # Safety
/// `session` must be valid. When `count > 0`, `gist_weights` must point to at least `count` initialized floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_record_attention_mass(
    session: *mut NmSession,
    layer: usize,
    kv_head: usize,
    gist_weights: *const f32,
    count: usize,
) -> NmStatus {
    if session.is_null() || (count > 0 && gist_weights.is_null()) {
        return NmStatus::ErrNull;
    }
    let s = unsafe { &mut *session };
    let cfg = s.inner.config();
    if layer >= cfg.num_global_layers || kv_head >= cfg.num_kv_heads {
        return NmStatus::ErrRange;
    }
    if count > 0 {
        let w = unsafe { slice::from_raw_parts(gist_weights, count) };
        s.inner.record_attention_mass(layer, kv_head, w);
    }
    NmStatus::Ok
}

/// Spills Tier 1 gist wells to NVMe and releases host RAM (requires `gist_residency == NVME`).
///
/// # Safety
/// `session` must be valid. `out_bytes` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_spill_gist(
    session: *mut NmSession,
    out_bytes: *mut u64,
) -> NmStatus {
    if session.is_null() {
        return NmStatus::ErrNull;
    }
    let s = unsafe { &mut *session };
    match s.inner.spill_gist_to_nvme() {
        Ok(bytes) => {
            if !out_bytes.is_null() {
                unsafe {
                    *out_bytes = bytes;
                }
            }
            NmStatus::Ok
        }
        Err(_) => NmStatus::ErrIo,
    }
}

/// Reloads Tier 1 gist wells from NVMe into host RAM if currently spilled.
///
/// # Safety
/// `session` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_ensure_gist_resident(session: *mut NmSession) -> NmStatus {
    if session.is_null() {
        return NmStatus::ErrNull;
    }
    let s = unsafe { &mut *session };
    match s.inner.ensure_gist_resident() {
        Ok(()) => NmStatus::Ok,
        Err(_) => NmStatus::ErrIo,
    }
}

/// Saves a full self-contained `NMS1` checkpoint of `session` atomically to `path_utf8`.
///
/// # Safety
/// `session` and `path_utf8` must be valid non-null pointers. `out_bytes` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_save_checkpoint(
    session: *mut NmSession,
    path_utf8: *const c_char,
    out_bytes: *mut u64,
) -> NmStatus {
    if session.is_null() || path_utf8.is_null() {
        return NmStatus::ErrNull;
    }
    let path_str = match unsafe { CStr::from_ptr(path_utf8) }.to_str() {
        Ok(p) if !p.is_empty() => p,
        Ok(_) => return NmStatus::ErrConfig,
        Err(_) => return NmStatus::ErrUtf8,
    };
    let s = unsafe { &mut *session };
    match s.inner.save_checkpoint(Path::new(path_str)) {
        Ok(bytes) => {
            if !out_bytes.is_null() {
                unsafe {
                    *out_bytes = bytes;
                }
            }
            NmStatus::Ok
        }
        Err(_) => NmStatus::ErrIo,
    }
}

/// Loads a previously saved `NMS1` session checkpoint from `path_utf8`.
///
/// # Safety
/// `path_utf8`, `cfg`, and `out` must be valid non-null pointers. `spill_path_utf8` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_load_checkpoint(
    path_utf8: *const c_char,
    cfg: *const NmConfig,
    spill_path_utf8: *const c_char,
    out: *mut *mut NmSession,
) -> NmStatus {
    if path_utf8.is_null() || cfg.is_null() || out.is_null() {
        return NmStatus::ErrNull;
    }
    ffi_guard(|| {
        let path_str = match unsafe { CStr::from_ptr(path_utf8) }.to_str() {
            Ok(p) if !p.is_empty() => p,
            Ok(_) => return NmStatus::ErrConfig,
            Err(_) => return NmStatus::ErrUtf8,
        };
        let rust_cfg = match NarmerConfig::try_from(unsafe { &*cfg }) {
            Ok(c) => c,
            Err(st) => return st,
        };
        let spill_str = if spill_path_utf8.is_null() {
            None
        } else {
            match unsafe { CStr::from_ptr(spill_path_utf8) }.to_str() {
                Ok(s) if !s.is_empty() => Some(s),
                Ok(_) => None,
                Err(_) => return NmStatus::ErrUtf8,
            }
        };
        match NarmerSession::load_checkpoint(Path::new(path_str), rust_cfg, spill_str.map(Path::new))
        {
            Ok(inner) => {
                let boxed = Box::new(NmSession { inner });
                unsafe {
                    *out = Box::into_raw(boxed);
                }
                NmStatus::Ok
            }
            Err(narmer_core::SessionInitError::Config(_)) => NmStatus::ErrConfig,
            Err(narmer_core::SessionInitError::Io(_)) => NmStatus::ErrIo,
        }
    })
}

/// Splits `text_utf8` into breadcrumb-framed overlapping chunks and invokes `cb` for each chunk.
///
/// # Safety
/// `text_utf8` must be a valid NUL-terminated UTF-8 C string and `cb` must be non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_chunk_document_with_breadcrumbs(
    text_utf8: *const c_char,
    max_chars: usize,
    overlap_chars: usize,
    cb: Option<NmChunkCallback>,
    user_ctx: *mut c_void,
) -> NmStatus {
    if text_utf8.is_null() {
        return NmStatus::ErrNull;
    }
    let Some(callback) = cb else {
        return NmStatus::ErrNull;
    };
    ffi_guard(|| {
        let text = match unsafe { CStr::from_ptr(text_utf8) }.to_str() {
            Ok(t) => t,
            Err(_) => return NmStatus::ErrUtf8,
        };
        let chunks = chunk_document_with_breadcrumbs(text, max_chars, overlap_chars);
        for chunk in chunks {
            let len = chunk.len();
            let Ok(cstr) = CString::new(chunk) else {
                return NmStatus::ErrUtf8;
            };
            let rc = callback(user_ctx, cstr.as_ptr(), len);
            if rc != NmStatus::Ok as i32 {
                return NmStatus::ErrIo;
            }
        }
        NmStatus::Ok
    })
}

/// Profiles tabular or multi-record JSON documents into a compact UTF-8 summary written into
/// `out_buf` (NUL-terminated). Sets `*out_len` to byte length excluding NUL (`0` if unstructured).
///
/// # Safety
/// `text_utf8` and `out_len` must be valid non-null pointers. When `out_buf_cap > 0`, `out_buf`
/// must point to at least `out_buf_cap` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_profile_structured_document(
    text_utf8: *const c_char,
    out_buf: *mut c_char,
    out_buf_cap: usize,
    out_len: *mut usize,
) -> NmStatus {
    if text_utf8.is_null() || out_len.is_null() {
        return NmStatus::ErrNull;
    }
    ffi_guard(|| {
        let text = match unsafe { CStr::from_ptr(text_utf8) }.to_str() {
            Ok(t) => t,
            Err(_) => return NmStatus::ErrUtf8,
        };
        let Some(summary) = profile_structured_document(text) else {
            unsafe {
                *out_len = 0;
                if !out_buf.is_null() && out_buf_cap > 0 {
                    *out_buf = 0;
                }
            }
            return NmStatus::Ok;
        };
        let bytes = summary.as_bytes();
        unsafe {
            *out_len = bytes.len();
        }
        if out_buf.is_null() || out_buf_cap < bytes.len() + 1 {
            return NmStatus::ErrBufferTooSmall;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf.cast::<u8>(), bytes.len());
            *out_buf.add(bytes.len()) = 0;
        }
        NmStatus::Ok
    })
}

/// Reads current session memory footprint and counters.
///
/// # Safety
/// `session` and `out` must be valid, aligned, non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nm_session_stats(
    session: *const NmSession,
    out: *mut NmStats,
) -> NmStatus {
    if session.is_null() || out.is_null() {
        return NmStatus::ErrNull;
    }
    let st = unsafe { &*session }.inner.stats();
    unsafe {
        *out = NmStats {
            true_len: st.true_len,
            turns: st.turns,
            field_resident_bytes_fp16: st.field_resident_bytes_fp16,
            gist_spill_bytes: st.gist_spill_bytes,
            gist_spilled: st.gist_spilled,
            orbital_ram_bytes: st.orbital_ram_bytes,
            orbital_hot_payload_bytes: st.orbital_hot_payload_bytes,
            orbital_disk_bytes: st.orbital_disk_bytes,
            orbital_records: st.orbital_records,
            orbital_evicted_records: st.orbital_evicted_records,
            total_merges: st.total_merges,
            last_recalled_records: st.last_recalled_records,
            last_recalled_tokens: st.last_recalled_tokens,
            rehydrate_cache_hits: st.rehydrate_cache_hits,
        };
    }
    NmStatus::Ok
}

#[cfg(test)]
mod frame_guard_tests {
    use super::*;

    #[test]
    fn c_api_frame_budget_helpers_validate_and_guard_host_frame_ctx() {
        let mut cfg = NmConfig::from(&NarmerConfig::default());
        assert_eq!(unsafe { nm_config_default(&mut cfg) }, NmStatus::Ok);

        let mut min_slots = 0usize;
        assert_eq!(
            unsafe { nm_config_min_frame_slots(&cfg, &mut min_slots) },
            NmStatus::Ok
        );
        assert_eq!(
            min_slots,
            cfg.anchor_cap + cfg.gist_cap + cfg.recalled_cap + cfg.bridge_cap + cfg.window_cap + 1
        );
        assert_eq!(
            unsafe { nm_config_validate_frame_ctx(&cfg, min_slots - 1) },
            NmStatus::ErrConfig
        );
        assert_eq!(
            unsafe { nm_config_validate_frame_ctx(&cfg, min_slots) },
            NmStatus::Ok
        );
        assert_eq!(
            unsafe { nm_config_min_frame_slots(std::ptr::null(), &mut min_slots) },
            NmStatus::ErrNull
        );
    }
}
