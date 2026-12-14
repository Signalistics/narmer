//! C99 ABI (`libnarmer.a` / `libnarmer.so`) matching `include/narmer.h`.
//!
//! Designed for zero-friction integration with Zig (`@cImport`), C, and C++ inference engines.

use std::ffi::{CStr, CString};
use std::io;
use std::os::raw::{c_char, c_void};
use std::path::Path;
use std::slice;

use narmer_core::{
    NarmerConfig, NarmerSession, OperatingMode, RehydrateJob, RehydratedToken, Rehydrator,
    ResidencyTier, RopeLayout,
};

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

    pub gist_residency: u32,
    pub orbital_residency: u32,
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
            gist_residency: c.gist_residency as u32,
            orbital_residency: c.orbital_residency as u32,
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
            gist_residency,
            orbital_residency,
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
    pub total_merges: u64,
    pub last_recalled_records: usize,
    pub last_recalled_tokens: usize,
}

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
    if cfg.is_null() || out.is_null() {
        return NmStatus::ErrNull;
    }
    let rust_cfg = match NarmerConfig::try_from(unsafe { &*cfg }) {
        Ok(c) => c,
        Err(st) => return st,
    };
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
    let len = cfg.num_global_layers * cfg.num_kv_heads * cfg.head_dim;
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
    let len = cfg.num_global_layers * cfg.num_kv_heads * cfg.head_dim;
    let k = unsafe { slice::from_raw_parts(k_post, len) };
    let val = unsafe { slice::from_raw_parts(v, len) };
    s.inner.push_token(k, val, stored_pos, token_id);
    NmStatus::Ok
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
    unsafe { &mut *session }.inner.flush_bridges();
    NmStatus::Ok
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
    if session.is_null() || user_text_utf8.is_null() || out.is_null() {
        return NmStatus::ErrNull;
    }
    let text = match unsafe { CStr::from_ptr(user_text_utf8) }.to_str() {
        Ok(t) => t,
        Err(_) => return NmStatus::ErrUtf8,
    };
    let s = unsafe { &mut *session };
    let kv_len = {
        let cfg = s.inner.config();
        cfg.num_global_layers * cfg.num_kv_heads * cfg.head_dim
    };

    let mut c_reh = cb.map(|f| CRehydrator {
        cb: f,
        user_ctx,
        kv_len,
    });
    let reh_opt: Option<&mut dyn Rehydrator> = c_reh.as_mut().map(|r| r as &mut dyn Rehydrator);
    match s.inner.begin_user_turn(text, reh_opt) {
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
    if session.is_null() || turn_text_utf8.is_null() {
        return NmStatus::ErrNull;
    }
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
    match s.inner.commit_user_turn_memory(
        text,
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
    let s = unsafe { &*session };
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
            std::ptr::copy_nonoverlapping(frame.k_frame.as_ptr(), out_k_frame, frame.k_frame.len());
        }
    }
    if !out_v_frame.is_null() {
        unsafe {
            std::ptr::copy_nonoverlapping(frame.v_frame.as_ptr(), out_v_frame, frame.v_frame.len());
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
            total_merges: st.total_merges,
            last_recalled_records: st.last_recalled_records,
            last_recalled_tokens: st.last_recalled_tokens,
        };
    }
    NmStatus::Ok
}
