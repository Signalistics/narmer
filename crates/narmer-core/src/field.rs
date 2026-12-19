//! Tier 1: Fixed-frame semantic field with pre-RoPE mass-weighted centroid merging.
//!
//! Layout presented to attention at every step:
//!   `[anchor][gist wells][recalled pool][bridge][window]`
//! with the active query pinned at `anchor_len + frame_span` once `true_len` exceeds the frame.

use std::collections::{HashSet, VecDeque};
use std::io;
use std::path::{Path, PathBuf};

use crate::codebook::{TopicCodebook, dot_slice, l2_norm};
use crate::config::NarmerConfig;
use crate::field_spill::{HeadGistSnapshot, load_gist_pools, save_gist_pools};
use crate::frame::{FramePlan, compute_frame_plan};
use crate::rope::RopeTable;

/// Identifies which band a materialized frame slot came from.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotKind {
    Anchor = 0,
    Gist = 1,
    Recalled = 2,
    Bridge = 3,
    Window = 4,
}

/// One merged (or singleton) gist well stored in pre-RoPE key space.
#[derive(Clone, Debug)]
pub struct Well {
    /// Pre-rotation key centroid (`head_dim`).
    pub k_pre: Vec<f32>,
    /// Value centroid (`head_dim`).
    pub v: Vec<f32>,
    /// Precomputed L2 norm of `k_pre` for fast cosine distance.
    pub k_norm: f32,
    /// Number of original tokens represented by this well.
    pub mass: f32,
    /// Mass-weighted representative position on the true token axis.
    pub pos: f64,
    /// Exponential moving average of attention mass received by this well.
    pub read_ema: f32,
    /// Consecutive steps where `read_ema` exceeded the monopoly threshold.
    pub monopoly_steps: u32,
    /// Assigned cluster in the online topic codebook.
    pub topic_id: u16,
    /// True token step at creation/last sharpness refresh.
    pub birth_step: u64,
}

/// An exact token entry held in the anchor or recalled pool (pre-RoPE key).
#[derive(Clone, Debug)]
pub struct ExactKv {
    pub k_pre: Vec<f32>,
    pub v: Vec<f32>,
    pub true_pos: u64,
}

/// An exact token held in the bridge or window (stored rotated at `stored_pos`).
#[derive(Clone, Debug)]
pub struct WindowEntry {
    pub k_post: Vec<f32>,
    pub v: Vec<f32>,
    pub stored_pos: f32,
    pub true_pos: u64,
    pub token_id: u32,
    pub is_sink: bool,
}

/// Materialized fixed-frame KV buffers ready for attention on one `(layer, kv_head)`.
#[derive(Clone, Debug)]
pub struct MaterializedFrame {
    /// Total valid KV slots in the frame.
    pub len: usize,
    /// Frame plan (query position and band offsets).
    pub plan: FramePlan,
    /// Rotated keys flattened `[len * head_dim]`.
    pub k_frame: Vec<f32>,
    /// Values flattened `[len * head_dim]`.
    pub v_frame: Vec<f32>,
    /// Additive pre-softmax logit bias per slot (`alpha * ln(M)` for gist, `0.0` for exact).
    pub attn_bias: Vec<f32>,
    /// Per-slot band identifier.
    pub slot_kinds: Vec<SlotKind>,
    /// Start index of gist wells inside `k_frame` / `attn_bias`.
    pub gist_offset: usize,
    /// Number of gist wells present.
    pub gist_count: usize,
}

/// One `(global_layer, kv_head)` semantic field state.
#[derive(Clone, Debug)]
pub struct HeadField {
    head_dim: usize,
    /// Stride for the persistent pairwise cosine-similarity Gram cache (`gist_cap + bridge_cap`).
    sim_stride: usize,
    /// Symmetric cached `dot(u_i, u_j)` (raw unclamped cosine similarity) for `0..wells.len()`.
    sim_cache: Vec<f32>,
    /// Flat contiguous unit-normalized pre-RoPE keys `[wells.len() * head_dim]` for new-token absorption.
    k_unit_flat: Vec<f32>,
    /// Compact L1-resident SoA mirror of hot merge-cost metadata (`mass`, `read_ema`, `topic_id`).
    well_mass: Vec<f32>,
    well_read_ema: Vec<f32>,
    well_topic: Vec<u16>,
    /// Bilinear Gram update count per well since last exact refresh (bounds FP32 drift to `< 1e-6`).
    well_gram_updates: Vec<u16>,
    has_nonzero_read: bool,
    /// Persistent per-row minimum merge cost and partner index across bridge flushes.
    row_best_cost: Vec<f32>,
    row_best_j: Vec<usize>,
    row_best_valid: bool,
    row_best_focus: Option<u16>,
    /// False after external (GPU) bridge drain/merge until `sim_cache` is rebuilt for CPU fallback.
    sim_cache_valid: bool,
    /// Per-head recycled `head_dim`-sized `Vec<f32>` pool to eliminate cross-thread allocator contention.
    vec_pool: Vec<Vec<f32>>,
    anchor: Vec<ExactKv>,
    /// Pre-rotated anchor keys at positions `0..anchor.len()` (immutable across compactions).
    anchor_k_post: Vec<f32>,
    wells: Vec<Well>,
    recalled: Vec<ExactKv>,
    bridge: VecDeque<WindowEntry>,
    window: VecDeque<WindowEntry>,
    codebook: TopicCodebook,
    total_merges: u64,
    total_filtered_sinks: u64,
    total_monopoly_releases: u64,
}

impl HeadField {
    pub fn new(cfg: &NarmerConfig) -> Self {
        let max_wells = cfg.gist_cap + cfg.bridge_cap + 1;
        Self {
            head_dim: cfg.head_dim,
            sim_stride: max_wells,
            sim_cache: vec![0.0; max_wells * max_wells],
            k_unit_flat: Vec::with_capacity(max_wells * cfg.head_dim),
            well_mass: Vec::with_capacity(max_wells),
            well_read_ema: Vec::with_capacity(max_wells),
            well_topic: Vec::with_capacity(max_wells),
            well_gram_updates: Vec::with_capacity(max_wells),
            has_nonzero_read: false,
            row_best_cost: vec![f32::INFINITY; max_wells],
            row_best_j: vec![0; max_wells],
            row_best_valid: false,
            row_best_focus: None,
            sim_cache_valid: true,
            vec_pool: Vec::with_capacity(cfg.bridge_cap * 4),
            anchor: Vec::with_capacity(cfg.anchor_cap),
            anchor_k_post: Vec::with_capacity(cfg.anchor_cap * cfg.head_dim),
            wells: Vec::with_capacity(max_wells),
            recalled: Vec::with_capacity(cfg.recalled_cap),
            bridge: VecDeque::with_capacity(cfg.bridge_cap + 1),
            window: VecDeque::with_capacity(cfg.window_cap + 1),
            codebook: TopicCodebook::new(cfg.head_dim, cfg.num_topics, cfg.topic_ema_alpha),
            total_merges: 0,
            total_filtered_sinks: 0,
            total_monopoly_releases: 0,
        }
    }

    pub fn anchor_len(&self) -> usize {
        self.anchor.len()
    }

    pub fn gist_len(&self) -> usize {
        self.wells.len()
    }

    pub fn active_focus_topic(&self) -> Option<u16> {
        self.codebook.active_focus_topic()
    }

    pub fn recalled_len(&self) -> usize {
        self.recalled.len()
    }

    pub fn bridge_len(&self) -> usize {
        self.bridge.len()
    }

    pub fn window_len(&self) -> usize {
        self.window.len()
    }

    pub fn total_merges(&self) -> u64 {
        self.total_merges
    }

    pub fn wells(&self) -> &[Well] {
        &self.wells
    }

    pub(crate) fn anchor(&self) -> &[ExactKv] {
        &self.anchor
    }

    pub(crate) fn bridge(&self) -> &VecDeque<WindowEntry> {
        &self.bridge
    }

    pub(crate) fn window(&self) -> &VecDeque<WindowEntry> {
        &self.window
    }

    pub(crate) fn codebook(&self) -> &TopicCodebook {
        &self.codebook
    }

    pub(crate) fn spill_tuple(&self) -> (&[Well], u64, u64, u64) {
        (
            &self.wells,
            self.total_merges,
            self.total_filtered_sinks,
            self.total_monopoly_releases,
        )
    }

    /// Releases gist wells and Gram scratch buffers from host RAM after spilling to NVMe.
    pub(crate) fn release_gist_ram(&mut self) {
        self.wells = Vec::new();
        self.k_unit_flat = Vec::new();
        self.well_mass = Vec::new();
        self.well_read_ema = Vec::new();
        self.well_topic = Vec::new();
        self.well_gram_updates = Vec::new();
        self.sim_cache = Vec::new();
        self.sim_stride = 0;
        self.row_best_cost = Vec::new();
        self.row_best_j = Vec::new();
        self.vec_pool = Vec::new();
        self.sim_cache_valid = false;
        self.row_best_valid = false;
    }

    /// Restores gist wells from an NVMe snapshot and rebuilds unit-key metadata.
    pub(crate) fn restore_gist_wells(&mut self, snap: HeadGistSnapshot) {
        let n = snap.wells.len();
        self.wells = snap.wells;
        self.total_merges = snap.total_merges;
        self.total_filtered_sinks = snap.total_filtered_sinks;
        self.total_monopoly_releases = snap.total_monopoly_releases;

        self.k_unit_flat.clear();
        self.k_unit_flat.reserve(n * self.head_dim);
        self.well_mass.clear();
        self.well_mass.reserve(n);
        self.well_read_ema.clear();
        self.well_read_ema.reserve(n);
        self.well_topic.clear();
        self.well_topic.reserve(n);
        self.well_gram_updates.clear();
        self.well_gram_updates.resize(n, 0);
        self.has_nonzero_read = false;

        for i in 0..n {
            let k_norm = self.wells[i].k_norm;
            let mass = self.wells[i].mass;
            let read_ema = self.wells[i].read_ema;
            let topic = self.wells[i].topic_id;
            let start = self.k_unit_flat.len();
            self.k_unit_flat.resize(start + self.head_dim, 0.0);
            let dst = &mut self.k_unit_flat[start..start + self.head_dim];
            if k_norm > 1e-8 {
                let inv = 1.0 / k_norm;
                for (o, &x) in dst.iter_mut().zip(self.wells[i].k_pre.iter()) {
                    *o = x * inv;
                }
            }
            self.well_mass.push(mass);
            self.well_read_ema.push(read_ema);
            self.well_topic.push(topic);
            if read_ema > 0.0 {
                self.has_nonzero_read = true;
            }
        }
        self.sim_cache_valid = false;
        self.row_best_valid = false;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn restore_checkpoint_state(
        &mut self,
        anchor: Vec<ExactKv>,
        gist_snap: HeadGistSnapshot,
        bridge: VecDeque<WindowEntry>,
        window: VecDeque<WindowEntry>,
        cb_count: usize,
        cb_centroids: Vec<f32>,
        cb_last_active: Vec<u64>,
        cb_focus_ema: Vec<f32>,
        rope: &RopeTable,
    ) {
        self.anchor_k_post.clear();
        self.anchor_k_post.reserve(anchor.len() * self.head_dim);
        for (idx, a) in anchor.iter().enumerate() {
            let start = self.anchor_k_post.len();
            self.anchor_k_post.resize(start + self.head_dim, 0.0);
            rope.rotate(
                &a.k_pre,
                &mut self.anchor_k_post[start..start + self.head_dim],
                idx as f32,
            );
        }
        self.anchor = anchor;
        self.restore_gist_wells(gist_snap);
        self.recalled.clear();
        self.bridge = bridge;
        self.window = window;
        self.codebook
            .restore(cb_count, cb_centroids, cb_last_active, cb_focus_ema);
    }

    /// Appends one exact anchor token (system prompt), de-rotated to `k_pre`.
    pub fn push_anchor(
        &mut self,
        k_post: &[f32],
        v: &[f32],
        stored_pos: f32,
        true_pos: u64,
        rope: &RopeTable,
        cap: usize,
    ) {
        if self.anchor.len() >= cap {
            return;
        }
        let anchor_idx = self.anchor.len();
        let mut k_pre = vec![0.0; self.head_dim];
        rope.inverse_rotate(k_post, &mut k_pre, stored_pos);
        let start = self.anchor_k_post.len();
        self.anchor_k_post.resize(start + self.head_dim, 0.0);
        if stored_pos == anchor_idx as f32 {
            self.anchor_k_post[start..start + self.head_dim].copy_from_slice(k_post);
        } else {
            rope.rotate(
                &k_pre,
                &mut self.anchor_k_post[start..start + self.head_dim],
                anchor_idx as f32,
            );
        }
        self.anchor.push(ExactKv {
            k_pre,
            v: v.to_vec(),
            true_pos,
        });
    }

    #[inline]
    fn alloc_vec_from(&mut self, src: &[f32]) -> Vec<f32> {
        if let Some(mut v) = self.vec_pool.pop() {
            v.clear();
            v.extend_from_slice(src);
            v
        } else {
            src.to_vec()
        }
    }

    #[inline]
    fn recycle_vec(&mut self, v: Vec<f32>) {
        if v.capacity() >= self.head_dim && self.vec_pool.len() < 1024 {
            self.vec_pool.push(v);
        }
    }

    /// Pushes one newly decoded/prefilled token into `[window]`.
    /// When `[window]` overflows, the oldest token moves to `[bridge]`.
    /// When `[bridge]` reaches `bridge_cap`, it is batch-absorbed into `[gist wells]`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_token(
        &mut self,
        k_post: &[f32],
        v: &[f32],
        stored_pos: f32,
        true_pos: u64,
        token_id: u32,
        is_sink: bool,
        cfg: &NarmerConfig,
        rope: &RopeTable,
    ) {
        let kv = self.alloc_vec_from(k_post);
        let vv = self.alloc_vec_from(v);
        self.window.push_back(WindowEntry {
            k_post: kv,
            v: vv,
            stored_pos,
            true_pos,
            token_id,
            is_sink,
        });

        while self.window.len() > cfg.window_cap {
            if let Some(evicted) = self.window.pop_front() {
                if !cfg.mode.uses_gist_field() {
                    // Streaming modes discard tokens leaving the window instead of merging into gist wells.
                    self.recycle_vec(evicted.k_post);
                    self.recycle_vec(evicted.v);
                    continue;
                }
                self.bridge.push_back(evicted);
            }
        }

        if cfg.mode.uses_gist_field() && self.bridge.len() >= cfg.bridge_cap {
            self.absorb_bridge(cfg, rope);
        }
    }

    /// Pushes one token into `[window]` -> `[bridge]` without running CPU merge_to_budget.
    /// Intended for batched GPU compaction (`drain_bridge_unmerged` + external GPU merge).
    #[allow(clippy::too_many_arguments)]
    pub fn push_token_deferred(
        &mut self,
        k_post: &[f32],
        v: &[f32],
        stored_pos: f32,
        true_pos: u64,
        token_id: u32,
        is_sink: bool,
        cfg: &NarmerConfig,
    ) {
        let kv = self.alloc_vec_from(k_post);
        let vv = self.alloc_vec_from(v);
        self.window.push_back(WindowEntry {
            k_post: kv,
            v: vv,
            stored_pos,
            true_pos,
            token_id,
            is_sink,
        });

        while self.window.len() > cfg.window_cap {
            if let Some(evicted) = self.window.pop_front() {
                if !cfg.mode.uses_gist_field() {
                    self.recycle_vec(evicted.k_post);
                    self.recycle_vec(evicted.v);
                    continue;
                }
                self.bridge.push_back(evicted);
            }
        }
    }

    /// Inverse-RoPEs and appends pending `[bridge]` tokens into `[wells]` without running CPU
    /// Gram-matrix updates or CPU `merge_to_budget` (ready for GPU batched compaction).
    pub fn drain_bridge_unmerged(&mut self, cfg: &NarmerConfig, rope: &RopeTable) {
        if self.bridge.is_empty() || !cfg.mode.uses_gist_field() {
            while let Some(e) = self.bridge.pop_front() {
                self.recycle_vec(e.k_post);
                self.recycle_vec(e.v);
            }
            return;
        }

        let half_rot = rope.rotary_dim() / 2;
        let mut sin_buf = vec![0.0_f32; half_rot];
        let mut cos_buf = vec![1.0_f32; half_rot];
        let mut step_sin = vec![0.0_f32; half_rot];
        let mut step_cos = vec![1.0_f32; half_rot];
        if half_rot > 0 {
            rope.fill_sin_cos(-1.0, &mut step_sin, &mut step_cos);
        }
        let mut prev_pos = f32::NAN;
        let mut run_steps = 0usize;

        while let Some(entry) = self.bridge.pop_front() {
            if entry.is_sink {
                self.total_filtered_sinks += 1;
                self.recycle_vec(entry.k_post);
                self.recycle_vec(entry.v);
                continue;
            }
            let mut k_pre_vec = if let Some(mut v) = self.vec_pool.pop() {
                v.resize(self.head_dim, 0.0);
                v
            } else {
                vec![0.0_f32; self.head_dim]
            };
            if half_rot > 0 {
                if entry.stored_pos == prev_pos + 1.0 && run_steps < 64 {
                    for k in 0..half_rot {
                        let s = sin_buf[k];
                        let c = cos_buf[k];
                        let ss = step_sin[k];
                        let sc = step_cos[k];
                        sin_buf[k] = s * sc + c * ss;
                        cos_buf[k] = c * sc - s * ss;
                    }
                    run_steps += 1;
                } else {
                    rope.fill_sin_cos(-entry.stored_pos, &mut sin_buf, &mut cos_buf);
                    run_steps = 0;
                }
                prev_pos = entry.stored_pos;
                rope.rotate_with_sc(&entry.k_post, &mut k_pre_vec, &sin_buf, &cos_buf);
            } else {
                k_pre_vec.copy_from_slice(&entry.k_post);
            }
            self.recycle_vec(entry.k_post);

            let k_norm = l2_norm(&k_pre_vec);
            let new_idx = self.wells.len();
            self.push_k_unit(&k_pre_vec, k_norm);
            let k_unit_slice =
                &self.k_unit_flat[new_idx * self.head_dim..(new_idx + 1) * self.head_dim];
            let topic_id =
                self.codebook
                    .assign_and_update_unit(k_unit_slice, k_norm, entry.true_pos);
            self.wells.push(Well {
                k_pre: k_pre_vec,
                v: entry.v,
                k_norm,
                mass: 1.0,
                pos: entry.true_pos as f64,
                read_ema: 0.0,
                monopoly_steps: 0,
                topic_id,
                birth_step: entry.true_pos,
            });
            self.well_mass.push(1.0);
            self.well_read_ema.push(0.0);
            self.well_topic.push(topic_id);
            self.well_gram_updates.push(0);
        }
        self.sim_cache_valid = false;
        self.row_best_valid = false;
    }

    /// Trims newly drained tail wells back to `cap` after GPU-resident compaction (recycling
    /// their backing vectors into `vec_pool`). The authoritative compacted wells remain in VRAM
    /// until `sync_resident_to_host` calls `apply_external_merge`.
    pub fn truncate_wells_for_gpu_resident(&mut self, cap: usize) {
        while self.wells.len() > cap {
            if let Some(w) = self.wells.pop() {
                self.recycle_vec(w.k_pre);
                self.recycle_vec(w.v);
            }
        }
        self.k_unit_flat.truncate(cap * self.head_dim);
        self.well_mass.truncate(cap);
        self.well_read_ema.truncate(cap);
        self.well_topic.truncate(cap);
        self.well_gram_updates.truncate(cap);
        self.sim_cache_valid = false;
        self.row_best_valid = false;
    }

    /// Replaces the active gist wells with externally (GPU) compacted results.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_external_merge(
        &mut self,
        new_count: usize,
        k_pre_flat: &[f32],
        v_flat: &[f32],
        k_norm: &[f32],
        mass: &[f32],
        true_pos: &[f64],
        read_ema: &[f32],
        topics: &[u16],
        merges_done: u64,
    ) {
        let d = self.head_dim;
        debug_assert_eq!(k_pre_flat.len(), new_count * d);
        debug_assert_eq!(v_flat.len(), new_count * d);
        while self.wells.len() > new_count {
            if let Some(w) = self.wells.pop() {
                self.recycle_vec(w.k_pre);
                self.recycle_vec(w.v);
            }
        }
        for i in 0..new_count {
            let off = i * d;
            if i < self.wells.len() {
                let w = &mut self.wells[i];
                w.k_pre.copy_from_slice(&k_pre_flat[off..off + d]);
                w.v.copy_from_slice(&v_flat[off..off + d]);
                w.k_norm = k_norm[i];
                w.mass = mass[i];
                w.pos = true_pos[i];
                w.read_ema = read_ema[i];
                w.monopoly_steps = 0;
                w.topic_id = topics[i];
                w.birth_step = true_pos[i].max(0.0) as u64;
            } else {
                let k_pre = self.alloc_vec_from(&k_pre_flat[off..off + d]);
                let v = self.alloc_vec_from(&v_flat[off..off + d]);
                self.wells.push(Well {
                    k_pre,
                    v,
                    k_norm: k_norm[i],
                    mass: mass[i],
                    pos: true_pos[i],
                    read_ema: read_ema[i],
                    monopoly_steps: 0,
                    topic_id: topics[i],
                    birth_step: true_pos[i].max(0.0) as u64,
                });
            }
        }
        self.well_mass.clear();
        self.well_mass.extend_from_slice(&mass[..new_count]);
        self.well_read_ema.clear();
        self.well_read_ema.extend_from_slice(&read_ema[..new_count]);
        self.has_nonzero_read = read_ema[..new_count].iter().any(|&r| r > 0.0);
        self.well_topic.clear();
        self.well_topic.extend_from_slice(&topics[..new_count]);
        self.well_gram_updates.clear();
        self.well_gram_updates.resize(new_count, 0);
        self.k_unit_flat.clear();
        for (i, &kn) in k_norm.iter().enumerate().take(new_count) {
            let off = i * d;
            self.push_k_unit(&k_pre_flat[off..off + d], kn);
        }
        self.total_merges = self.total_merges.saturating_add(merges_done);
        self.sim_cache_valid = false;
        self.row_best_valid = false;
    }

    /// Absorbs all pending `[bridge]` tokens into `[gist wells]` and merges back to `gist_cap`.
    pub fn absorb_bridge(&mut self, cfg: &NarmerConfig, rope: &RopeTable) {
        if self.bridge.is_empty() || !cfg.mode.uses_gist_field() {
            while let Some(e) = self.bridge.pop_front() {
                self.recycle_vec(e.k_post);
                self.recycle_vec(e.v);
            }
            return;
        }

        let old_n = self.wells.len();
        let half_rot = rope.rotary_dim() / 2;
        let mut sin_buf = vec![0.0_f32; half_rot];
        let mut cos_buf = vec![1.0_f32; half_rot];
        let mut step_sin = vec![0.0_f32; half_rot];
        let mut step_cos = vec![1.0_f32; half_rot];
        if half_rot > 0 {
            rope.fill_sin_cos(-1.0, &mut step_sin, &mut step_cos);
        }
        let mut prev_pos = f32::NAN;
        let mut run_steps = 0usize;

        while let Some(entry) = self.bridge.pop_front() {
            if entry.is_sink {
                self.total_filtered_sinks += 1;
                self.recycle_vec(entry.k_post);
                self.recycle_vec(entry.v);
                continue;
            }
            let mut k_pre_vec = if let Some(mut v) = self.vec_pool.pop() {
                v.resize(self.head_dim, 0.0);
                v
            } else {
                vec![0.0_f32; self.head_dim]
            };
            if half_rot > 0 {
                if entry.stored_pos == prev_pos + 1.0 && run_steps < 64 {
                    for k in 0..half_rot {
                        let s = sin_buf[k];
                        let c = cos_buf[k];
                        let ss = step_sin[k];
                        let sc = step_cos[k];
                        sin_buf[k] = s * sc + c * ss;
                        cos_buf[k] = c * sc - s * ss;
                    }
                    run_steps += 1;
                } else {
                    rope.fill_sin_cos(-entry.stored_pos, &mut sin_buf, &mut cos_buf);
                    run_steps = 0;
                }
                prev_pos = entry.stored_pos;
                rope.rotate_with_sc(&entry.k_post, &mut k_pre_vec, &sin_buf, &cos_buf);
            } else {
                k_pre_vec.copy_from_slice(&entry.k_post);
            }
            self.recycle_vec(entry.k_post);

            let k_norm = l2_norm(&k_pre_vec);
            let new_idx = self.wells.len();
            self.push_k_unit(&k_pre_vec, k_norm);
            let k_unit_slice =
                &self.k_unit_flat[new_idx * self.head_dim..(new_idx + 1) * self.head_dim];
            let topic_id =
                self.codebook
                    .assign_and_update_unit(k_unit_slice, k_norm, entry.true_pos);
            self.wells.push(Well {
                k_pre: k_pre_vec,
                v: entry.v,
                k_norm,
                mass: 1.0,
                pos: entry.true_pos as f64,
                read_ema: 0.0,
                monopoly_steps: 0,
                topic_id,
                birth_step: entry.true_pos,
            });
            self.well_mass.push(1.0);
            self.well_read_ema.push(0.0);
            self.well_topic.push(topic_id);
            self.well_gram_updates.push(0);
            self.ensure_sim_capacity(self.wells.len());
            self.recompute_sim_row(new_idx);
        }

        self.merge_to_budget(cfg, old_n);
    }

    /// Clears the ephemeral `[recalled pool]` at the start of a new user turn.
    pub fn clear_recalled(&mut self) {
        self.recalled.clear();
    }

    /// Injects rehydrated `(K_post, V)` entries into `[recalled pool]` (de-rotated to `k_pre`).
    pub fn push_recalled(
        &mut self,
        k_post: &[f32],
        v: &[f32],
        rehydrate_pos: f32,
        true_pos: u64,
        rope: &RopeTable,
        recalled_cap: usize,
    ) {
        if self.recalled.len() >= recalled_cap {
            return;
        }
        let mut k_pre = vec![0.0; self.head_dim];
        rope.inverse_rotate(k_post, &mut k_pre, rehydrate_pos);
        self.recalled.push(ExactKv {
            k_pre,
            v: v.to_vec(),
            true_pos,
        });
    }

    /// Updates per-well attention read EMA and releases monopolizing wells (§3.1 Maintenance).
    pub fn record_attention_mass(&mut self, gist_weights: &[f32], step: u64, cfg: &NarmerConfig) {
        let n = self.wells.len().min(gist_weights.len());
        let decay = cfg.read_ema_decay;
        let one_minus_decay = 1.0 - decay;
        self.codebook.decay_focus();
        self.row_best_valid = false;

        for (i, (well, &gw)) in self
            .wells
            .iter_mut()
            .zip(gist_weights.iter())
            .take(n)
            .enumerate()
        {
            let w_att = gw.max(0.0);
            well.read_ema = decay * well.read_ema + one_minus_decay * w_att;
            self.codebook.record_focus(well.topic_id, w_att, step);

            if well.read_ema >= cfg.monopoly_ema_threshold {
                well.monopoly_steps = well.monopoly_steps.saturating_add(1);
                if well.monopoly_steps >= cfg.monopoly_max_steps {
                    // Release monopolizing well by damping its mass and attention protection.
                    well.read_ema *= 0.1;
                    well.mass = well.mass.sqrt().max(1.0);
                    well.monopoly_steps = 0;
                    self.total_monopoly_releases += 1;
                }
            } else {
                well.monopoly_steps = 0;
            }
            self.well_mass[i] = well.mass;
            self.well_read_ema[i] = well.read_ema;
            if well.read_ema > 0.0 {
                self.has_nonzero_read = true;
            }
        }
    }

    fn ensure_sim_capacity(&mut self, needed: usize) {
        if needed <= self.sim_stride {
            return;
        }
        let new_stride = needed.next_power_of_two();
        let mut new_cache = vec![0.0_f32; new_stride * new_stride];
        let old_n = self.wells.len().min(self.sim_stride);
        for i in 0..old_n {
            let src = &self.sim_cache[i * self.sim_stride..i * self.sim_stride + old_n];
            let dst = &mut new_cache[i * new_stride..i * new_stride + old_n];
            dst.copy_from_slice(src);
        }
        self.sim_stride = new_stride;
        self.sim_cache = new_cache;
    }

    fn push_k_unit(&mut self, k_pre: &[f32], k_norm: f32) {
        let start = self.k_unit_flat.len();
        self.k_unit_flat.resize(start + self.head_dim, 0.0);
        let dst = &mut self.k_unit_flat[start..start + self.head_dim];
        if k_norm > 1e-8 {
            let inv = 1.0 / k_norm;
            for (dst_v, &src_v) in dst.iter_mut().zip(k_pre.iter()) {
                *dst_v = src_v * inv;
            }
        }
    }

    fn update_k_unit(&mut self, idx: usize) {
        let d = self.head_dim;
        let k_norm = self.wells[idx].k_norm;
        let k_pre = &self.wells[idx].k_pre;
        let dst = &mut self.k_unit_flat[idx * d..(idx + 1) * d];
        if k_norm > 1e-8 {
            let inv = 1.0 / k_norm;
            for (dst_v, &src_v) in dst.iter_mut().zip(k_pre.iter()) {
                *dst_v = src_v * inv;
            }
        } else {
            dst.fill(0.0);
        }
    }

    fn swap_remove_k_unit(&mut self, dst_idx: usize, last_idx: usize) {
        let d = self.head_dim;
        if dst_idx != last_idx {
            let src_start = last_idx * d;
            let dst_start = dst_idx * d;
            self.k_unit_flat
                .copy_within(src_start..src_start + d, dst_start);
        }
        self.k_unit_flat.truncate(last_idx * d);
    }

    fn recompute_sim_row(&mut self, idx: usize) {
        let n = self.wells.len();
        let s = self.sim_stride;
        let d = self.head_dim;
        self.sim_cache[idx * s + idx] = 1.0;
        let ki_off = idx * d;
        let ki_zero = self.wells[idx].k_norm <= 1e-8;
        if ki_zero {
            for j in 0..n {
                if j != idx {
                    self.sim_cache[idx * s + j] = 0.0;
                    self.sim_cache[j * s + idx] = 0.0;
                }
            }
            return;
        }
        let k_unit = &self.k_unit_flat;
        let ki = &k_unit[ki_off..ki_off + d];
        let mut j = 0usize;
        while j + 4 <= n {
            let sims = crate::codebook::dot_slab_4rows(ki, &k_unit[j * d..(j + 4) * d], d);
            for (k, &sim) in sims.iter().enumerate() {
                let col = j + k;
                if col != idx {
                    self.sim_cache[idx * s + col] = sim;
                    self.sim_cache[col * s + idx] = sim;
                }
            }
            j += 4;
        }
        while j < n {
            if j != idx {
                let kj = &k_unit[j * d..(j + 1) * d];
                let sim = dot_slice(ki, kj);
                self.sim_cache[idx * s + j] = sim;
                self.sim_cache[j * s + idx] = sim;
            }
            j += 1;
        }
    }

    /// Moves row/col `last_idx` into `dst_idx` in the cached cosine-similarity Gram matrix
    /// after `wells.swap_remove(dst_idx)`.
    fn swap_remove_sim_row(&mut self, dst_idx: usize, last_idx: usize) {
        if dst_idx == last_idx {
            return;
        }
        let s = self.sim_stride;
        for k in 0..last_idx {
            if k == dst_idx {
                continue;
            }
            let v = self.sim_cache[last_idx * s + k];
            self.sim_cache[dst_idx * s + k] = v;
            self.sim_cache[k * s + dst_idx] = v;
        }
        self.sim_cache[dst_idx * s + dst_idx] = 1.0;
    }

    /// Exact O(N) bilinear Gram update for merging `src_idx` into `dst_idx` (`dst_idx < src_idx`)
    /// fused with swap-compacting `last_idx -> src_idx` (`new_n == last_idx`).
    fn bilinear_update_and_swap_remove_sim(
        &mut self,
        dst_idx: usize,
        src_idx: usize,
        last_idx: usize,
        alpha: f32,
        beta: f32,
    ) {
        let s = self.sim_stride;
        let dst_off = dst_idx * s;
        let src_off = src_idx * s;
        let last_off = last_idx * s;
        let swap_needed = src_idx < last_idx;
        let s_dst_new_src = if swap_needed {
            alpha * self.sim_cache[dst_off + last_idx] + beta * self.sim_cache[src_off + last_idx]
        } else {
            0.0
        };

        for k in 0..last_idx {
            if k == dst_idx || k == src_idx {
                continue;
            }
            let s_new = alpha * self.sim_cache[dst_off + k] + beta * self.sim_cache[src_off + k];
            self.sim_cache[dst_off + k] = s_new;
            self.sim_cache[k * s + dst_idx] = s_new;
            if swap_needed {
                let s_sw = self.sim_cache[last_off + k];
                self.sim_cache[src_off + k] = s_sw;
                self.sim_cache[k * s + src_idx] = s_sw;
            }
        }
        self.sim_cache[dst_off + dst_idx] = 1.0;
        if swap_needed {
            self.sim_cache[dst_off + src_idx] = s_dst_new_src;
            self.sim_cache[src_off + dst_idx] = s_dst_new_src;
            self.sim_cache[src_off + src_idx] = 1.0;
        }
    }

    /// Merges lowest-cost pairs until `self.wells.len() <= cfg.gist_cap`,
    /// using the persistent O(N) bilinear Gram-matrix cache and persistent
    /// per-row minimum cache (`O(N)` per merge instead of `O(N * D)`).
    fn merge_to_budget(&mut self, cfg: &NarmerConfig, old_n: usize) {
        if self.wells.len() <= cfg.gist_cap {
            self.row_best_valid = false;
            return;
        }
        let mut old_n = old_n;
        if !self.sim_cache_valid {
            let n_cur = self.wells.len();
            self.ensure_sim_capacity(n_cur);
            for i in 0..n_cur {
                self.recompute_sim_row(i);
            }
            self.sim_cache_valid = true;
            self.row_best_valid = false;
            old_n = 0;
        }
        let focus_topic = self.codebook.active_focus_topic();
        let s = self.sim_stride;
        let n_init = self.wells.len();

        if self.row_best_cost.len() < n_init {
            self.row_best_cost.resize(n_init, f32::INFINITY);
            self.row_best_j.resize(n_init, 0);
        }

        let focus_topic_raw: u32 = focus_topic.map_or(u32::MAX, u32::from);
        let lambda_mass = cfg.lambda_mass;
        let lambda_read = cfg.lambda_read;
        let topic_pen = 1.0 + cfg.lambda_topic;
        let focus_pen = 1.0 + cfg.lambda_focus;
        let has_read = self.has_nonzero_read;

        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        fn pair_cost_from_sim(
            sim: f32,
            mi: f32,
            mj: f32,
            ri: f32,
            rj: f32,
            ti: u16,
            tj: u16,
            i_focus: bool,
            focus_topic_raw: u32,
            lambda_mass: f32,
            lambda_read: f32,
            topic_pen: f32,
            focus_pen: f32,
            has_read: bool,
        ) -> f32 {
            let dist = (1.0 - sim.clamp(-1.0, 1.0)).max(0.0);
            let mass_factor = 1.0 + lambda_mass * fast_exact_mass_ln(1.0 + mi + mj);
            let mut mult = mass_factor;
            if has_read {
                mult *= 1.0 + lambda_read * (ri + rj);
            }
            if ti != tj {
                mult *= topic_pen;
            }
            if i_focus || u32::from(tj) == focus_topic_raw {
                mult *= focus_pen;
            }
            (dist + 1e-5) * mult
        }

        let compute_row = |i: usize,
                           n: usize,
                           well_mass: &[f32],
                           well_read: &[f32],
                           well_topic: &[u16],
                           sim_cache: &[f32],
                           row_best_cost: &mut [f32],
                           row_best_j: &mut [usize]| {
            let mut bc = f32::INFINITY;
            let mut bj = i + 1;
            if i + 1 < n {
                let mi = well_mass[i];
                let ri = well_read[i];
                let ti = well_topic[i];
                let i_focus = u32::from(ti) == focus_topic_raw;
                let row = &sim_cache[i * s..i * s + n];
                for j in (i + 1)..n {
                    let cost = pair_cost_from_sim(
                        row[j],
                        mi,
                        well_mass[j],
                        ri,
                        well_read[j],
                        ti,
                        well_topic[j],
                        i_focus,
                        focus_topic_raw,
                        lambda_mass,
                        lambda_read,
                        topic_pen,
                        focus_pen,
                        has_read,
                    );
                    if cost < bc {
                        bc = cost;
                        bj = j;
                    }
                }
            }
            row_best_cost[i] = bc;
            row_best_j[i] = bj;
        };

        if self.row_best_valid && self.row_best_focus == focus_topic && old_n <= n_init {
            for i in 0..old_n {
                let mi = self.well_mass[i];
                let ri = self.well_read_ema[i];
                let ti = self.well_topic[i];
                let i_focus = u32::from(ti) == focus_topic_raw;
                let row = &self.sim_cache[i * s..i * s + n_init];
                let mut bc = self.row_best_cost[i];
                let mut bj = self.row_best_j[i];
                for (j, &sim_ij) in row.iter().enumerate().skip(old_n) {
                    let cost = pair_cost_from_sim(
                        sim_ij,
                        mi,
                        self.well_mass[j],
                        ri,
                        self.well_read_ema[j],
                        ti,
                        self.well_topic[j],
                        i_focus,
                        focus_topic_raw,
                        lambda_mass,
                        lambda_read,
                        topic_pen,
                        focus_pen,
                        has_read,
                    );
                    if cost < bc || (cost == bc && j < bj) {
                        bc = cost;
                        bj = j;
                    }
                }
                self.row_best_cost[i] = bc;
                self.row_best_j[i] = bj;
            }
            for i in old_n..n_init {
                compute_row(
                    i,
                    n_init,
                    &self.well_mass,
                    &self.well_read_ema,
                    &self.well_topic,
                    &self.sim_cache,
                    &mut self.row_best_cost,
                    &mut self.row_best_j,
                );
            }
        } else {
            for i in 0..n_init {
                compute_row(
                    i,
                    n_init,
                    &self.well_mass,
                    &self.well_read_ema,
                    &self.well_topic,
                    &self.sim_cache,
                    &mut self.row_best_cost,
                    &mut self.row_best_j,
                );
            }
        }

        const GRAM_REFRESH_INTERVAL: u16 = 64;

        while self.wells.len() > cfg.gist_cap {
            let n = self.wells.len();
            let mut best_i = 0usize;
            let mut best_cost = f32::INFINITY;
            for (i, &c) in self.row_best_cost.iter().enumerate().take(n - 1) {
                if c < best_cost {
                    best_cost = c;
                    best_i = i;
                }
            }
            let best_j = self.row_best_j[best_i];

            let last_idx = n - 1;
            let wj = self.wells.swap_remove(best_j);
            self.well_mass.swap_remove(best_j);
            self.well_read_ema.swap_remove(best_j);
            self.well_topic.swap_remove(best_j);
            let src_gram_updates = self.well_gram_updates.swap_remove(best_j);
            self.swap_remove_k_unit(best_j, last_idx);

            let wi = &mut self.wells[best_i];
            let (alpha, beta) = merge_wells_in_place(wi, &wj, cfg);
            self.well_mass[best_i] = wi.mass;
            self.well_read_ema[best_i] = wi.read_ema;
            self.well_topic[best_i] = wi.topic_id;
            self.recycle_vec(wj.k_pre);
            self.recycle_vec(wj.v);
            self.update_k_unit(best_i);

            let next_updates = if alpha == 0.0 {
                src_gram_updates
            } else if beta == 0.0 {
                self.well_gram_updates[best_i]
            } else {
                self.well_gram_updates[best_i]
                    .max(src_gram_updates)
                    .saturating_add(1)
            };

            if next_updates >= GRAM_REFRESH_INTERVAL {
                self.swap_remove_sim_row(best_j, last_idx);
                self.recompute_sim_row(best_i);
                self.well_gram_updates[best_i] = 0;
            } else {
                self.bilinear_update_and_swap_remove_sim(best_i, best_j, last_idx, alpha, beta);
                self.well_gram_updates[best_i] = next_updates;
            }
            self.total_merges += 1;

            let new_n = n - 1;

            compute_row(
                best_i,
                new_n,
                &self.well_mass,
                &self.well_read_ema,
                &self.well_topic,
                &self.sim_cache,
                &mut self.row_best_cost,
                &mut self.row_best_j,
            );
            if best_j < new_n {
                compute_row(
                    best_j,
                    new_n,
                    &self.well_mass,
                    &self.well_read_ema,
                    &self.well_topic,
                    &self.sim_cache,
                    &mut self.row_best_cost,
                    &mut self.row_best_j,
                );
            }

            let m_bi = self.well_mass[best_i];
            let r_bi = self.well_read_ema[best_i];
            let t_bi = self.well_topic[best_i];
            let bi_focus = u32::from(t_bi) == focus_topic_raw;
            let bi_off = best_i * s;
            let has_bj = best_j < new_n;
            let bj_off = best_j * s;
            let (m_bj, r_bj, t_bj, bj_focus) = if has_bj {
                let tb = self.well_topic[best_j];
                (
                    self.well_mass[best_j],
                    self.well_read_ema[best_j],
                    tb,
                    u32::from(tb) == focus_topic_raw,
                )
            } else {
                (0.0, 0.0, 0, false)
            };

            for r in 0..new_n {
                if r == best_i || r == best_j {
                    continue;
                }
                let old_j = self.row_best_j[r];
                if old_j == best_i || old_j == best_j || old_j == last_idx {
                    compute_row(
                        r,
                        new_n,
                        &self.well_mass,
                        &self.well_read_ema,
                        &self.well_topic,
                        &self.sim_cache,
                        &mut self.row_best_cost,
                        &mut self.row_best_j,
                    );
                } else {
                    let mr = self.well_mass[r];
                    let rr = self.well_read_ema[r];
                    let tr = self.well_topic[r];
                    let r_focus = u32::from(tr) == focus_topic_raw;
                    if best_i > r {
                        // Sequential L1-friendly symmetric read: sim_cache[best_i, r] == sim_cache[r, best_i].
                        let c = pair_cost_from_sim(
                            self.sim_cache[bi_off + r],
                            mr,
                            m_bi,
                            rr,
                            r_bi,
                            tr,
                            t_bi,
                            r_focus || bi_focus,
                            focus_topic_raw,
                            lambda_mass,
                            lambda_read,
                            topic_pen,
                            focus_pen,
                            has_read,
                        );
                        if c < self.row_best_cost[r]
                            || (c == self.row_best_cost[r] && best_i < self.row_best_j[r])
                        {
                            self.row_best_cost[r] = c;
                            self.row_best_j[r] = best_i;
                        }
                    }
                    if has_bj && best_j > r {
                        let c = pair_cost_from_sim(
                            self.sim_cache[bj_off + r],
                            mr,
                            m_bj,
                            rr,
                            r_bj,
                            tr,
                            t_bj,
                            r_focus || bj_focus,
                            focus_topic_raw,
                            lambda_mass,
                            lambda_read,
                            topic_pen,
                            focus_pen,
                            has_read,
                        );
                        if c < self.row_best_cost[r]
                            || (c == self.row_best_cost[r] && best_j < self.row_best_j[r])
                        {
                            self.row_best_cost[r] = c;
                            self.row_best_j[r] = best_j;
                        }
                    }
                }
            }
        }
        self.row_best_valid = true;
        self.row_best_focus = focus_topic;
    }

    /// Materializes `[anchor][gist][recalled][bridge][window]` into rotated frame buffers.
    ///
    /// When `dense_query_pos` is `true`, the frame span is tightened to `total_slots - anchor_len`
    /// so the window ends at `total_slots - 1` and a dense causal engine feeding the next token
    /// at integer position `total_slots` sees exact contiguous relative RoPE distances (`1, 2, ..., W`).
    pub fn materialize_frame_with(
        &self,
        true_len: u64,
        cfg: &NarmerConfig,
        rope: &RopeTable,
        dense_query_pos: bool,
    ) -> MaterializedFrame {
        let gist_true_pos: Vec<f64> = self.wells.iter().map(|w| w.pos).collect();
        let effective_span = if dense_query_pos {
            self.wells.len() + self.recalled.len() + self.bridge.len() + self.window.len()
        } else {
            cfg.frame_span
        };
        let plan = compute_frame_plan(
            true_len,
            self.anchor.len(),
            effective_span,
            &gist_true_pos,
            self.recalled.len(),
            self.bridge.len(),
            self.window.len(),
        );

        let total_len = self.anchor.len()
            + self.wells.len()
            + self.recalled.len()
            + self.bridge.len()
            + self.window.len();

        let d = self.head_dim;
        let mut k_frame = vec![0.0_f32; total_len * d];
        let mut v_frame = Vec::with_capacity(total_len * d);
        let mut attn_bias = Vec::with_capacity(total_len);
        let mut slot_kinds = Vec::with_capacity(total_len);

        let half_rot = rope.rotary_dim() / 2;
        let mut sin_buf = vec![0.0_f32; half_rot];
        let mut cos_buf = vec![1.0_f32; half_rot];
        let mut step_sin = vec![0.0_f32; half_rot];
        let mut step_cos = vec![1.0_f32; half_rot];
        if half_rot > 0 {
            rope.fill_sin_cos(1.0, &mut step_sin, &mut step_cos);
        }
        let mut slot = 0usize;

        // 1. Anchor [0 .. anchor_len) — reuse pre-rotated keys directly!
        if !self.anchor.is_empty() {
            let n = self.anchor.len();
            k_frame[..n * d].copy_from_slice(&self.anchor_k_post);
            for a in &self.anchor {
                v_frame.extend_from_slice(&a.v);
            }
            attn_bias.resize(n, 0.0);
            slot_kinds.resize(n, SlotKind::Anchor);
            slot += n;
        }

        // 2. Gist wells at mapped frame positions with log-mass additive bias
        let gist_offset = self.anchor.len();
        let gist_count = self.wells.len();
        for (i, w) in self.wells.iter().enumerate() {
            let k_dst = &mut k_frame[slot * d..(slot + 1) * d];
            if half_rot > 0 {
                let pos = plan.gist_positions[i];
                rope.fill_sin_cos(pos, &mut sin_buf, &mut cos_buf);
                rope.rotate_with_sc(&w.k_pre, k_dst, &sin_buf, &cos_buf);
            } else {
                k_dst.copy_from_slice(&w.k_pre);
            }
            v_frame.extend_from_slice(&w.v);
            attn_bias.push(if w.mass > 1.0 {
                (cfg.mass_bias_alpha * fast_exact_mass_ln(w.mass)).min(cfg.mass_bias_max)
            } else {
                0.0
            });
            slot_kinds.push(SlotKind::Gist);
            slot += 1;
        }

        // 3. Ephemeral recalled pool immediately behind bridge/window (unit-step positions)
        for (i, r) in self.recalled.iter().enumerate() {
            let k_dst = &mut k_frame[slot * d..(slot + 1) * d];
            if half_rot > 0 {
                if i % 64 == 0 {
                    rope.fill_sin_cos(plan.recalled_start + i as f32, &mut sin_buf, &mut cos_buf);
                } else {
                    for k in 0..half_rot {
                        let s = sin_buf[k];
                        let c = cos_buf[k];
                        let ss = step_sin[k];
                        let sc = step_cos[k];
                        sin_buf[k] = s * sc + c * ss;
                        cos_buf[k] = c * sc - s * ss;
                    }
                }
                rope.rotate_with_sc(&r.k_pre, k_dst, &sin_buf, &cos_buf);
            } else {
                k_dst.copy_from_slice(&r.k_pre);
            }
            v_frame.extend_from_slice(&r.v);
            attn_bias.push(0.0);
            slot_kinds.push(SlotKind::Recalled);
            slot += 1;
        }

        // 4. Bridge via composed RoPE shift R(x_frame - x_stored) — reuse trig across constant-delta runs
        let mut last_delta = f32::NAN;
        for (i, b) in self.bridge.iter().enumerate() {
            let k_dst = &mut k_frame[slot * d..(slot + 1) * d];
            if half_rot > 0 {
                let delta = (plan.bridge_start + i as f32) - b.stored_pos;
                if delta != last_delta {
                    rope.fill_sin_cos(delta, &mut sin_buf, &mut cos_buf);
                    last_delta = delta;
                }
                rope.rotate_with_sc(&b.k_post, k_dst, &sin_buf, &cos_buf);
            } else {
                k_dst.copy_from_slice(&b.k_post);
            }
            v_frame.extend_from_slice(&b.v);
            attn_bias.push(0.0);
            slot_kinds.push(SlotKind::Bridge);
            slot += 1;
        }

        // 5. Recent exact window via composed RoPE shift R(x_frame - x_stored) — reuse trig across constant-delta runs
        for (i, w) in self.window.iter().enumerate() {
            let k_dst = &mut k_frame[slot * d..(slot + 1) * d];
            if half_rot > 0 {
                let delta = (plan.window_start + i as f32) - w.stored_pos;
                if delta != last_delta {
                    rope.fill_sin_cos(delta, &mut sin_buf, &mut cos_buf);
                    last_delta = delta;
                }
                rope.rotate_with_sc(&w.k_post, k_dst, &sin_buf, &cos_buf);
            } else {
                k_dst.copy_from_slice(&w.k_post);
            }
            v_frame.extend_from_slice(&w.v);
            attn_bias.push(0.0);
            slot_kinds.push(SlotKind::Window);
            slot += 1;
        }

        MaterializedFrame {
            len: total_len,
            plan,
            k_frame,
            v_frame,
            attn_bias,
            slot_kinds,
            gist_offset,
            gist_count,
        }
    }

    /// Total materialized slot count for this head.
    #[inline]
    pub fn total_slots(&self) -> usize {
        self.anchor.len()
            + self.wells.len()
            + self.recalled.len()
            + self.bridge.len()
            + self.window.len()
    }

    /// Writes this head's dense materialized `(K, V)` directly into interleaved per-layer
    /// output buffers (`[slot * row_stride + head_offset .. + head_dim]`) with zero intermediate
    /// `MaterializedFrame` allocation or second pass copy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn materialize_dense_into_strided(
        &self,
        true_len: u64,
        rope: &RopeTable,
        k_dst: &mut [f32],
        v_dst: &mut [f32],
        head_offset: usize,
        row_stride: usize,
        max_slots: usize,
    ) {
        let head_slots = self.total_slots();
        assert!(
            head_slots <= max_slots,
            "head total_slots ({head_slots}) exceeds allocated frame slots ({max_slots})"
        );
        let required = max_slots * row_stride;
        assert!(
            k_dst.len() >= required && v_dst.len() >= required,
            "destination slice too small: k={}, v={}, required={required}",
            k_dst.len(),
            v_dst.len()
        );
        let gist_true_pos: Vec<f64> = self.wells.iter().map(|w| w.pos).collect();
        let effective_span =
            self.wells.len() + self.recalled.len() + self.bridge.len() + self.window.len();
        let plan = compute_frame_plan(
            true_len,
            self.anchor.len(),
            effective_span,
            &gist_true_pos,
            self.recalled.len(),
            self.bridge.len(),
            self.window.len(),
        );

        let d = self.head_dim;
        let half_rot = rope.rotary_dim() / 2;
        let mut sin_stack = [0.0_f32; 256];
        let mut cos_stack = [1.0_f32; 256];
        let mut step_sin_stack = [0.0_f32; 256];
        let mut step_cos_stack = [1.0_f32; 256];
        let mut sin_heap = Vec::new();
        let mut cos_heap = Vec::new();
        let mut step_sin_heap = Vec::new();
        let mut step_cos_heap = Vec::new();
        let (sin_buf, cos_buf, step_sin, step_cos): (&mut [f32], &mut [f32], &mut [f32], &mut [f32]) =
            if half_rot <= 256 {
                (
                    &mut sin_stack[..half_rot],
                    &mut cos_stack[..half_rot],
                    &mut step_sin_stack[..half_rot],
                    &mut step_cos_stack[..half_rot],
                )
            } else {
                sin_heap.resize(half_rot, 0.0);
                cos_heap.resize(half_rot, 1.0);
                step_sin_heap.resize(half_rot, 0.0);
                step_cos_heap.resize(half_rot, 1.0);
                (
                    &mut sin_heap,
                    &mut cos_heap,
                    &mut step_sin_heap,
                    &mut step_cos_heap,
                )
            };
        if half_rot > 0 {
            rope.fill_sin_cos(1.0, step_sin, step_cos);
        }
        let mut slot = 0usize;

        for (i, a) in self.anchor.iter().enumerate() {
            let dst = slot * row_stride + head_offset;
            k_dst[dst..dst + d].copy_from_slice(&self.anchor_k_post[i * d..(i + 1) * d]);
            v_dst[dst..dst + d].copy_from_slice(&a.v);
            slot += 1;
        }

        for (i, w) in self.wells.iter().enumerate() {
            let dst = slot * row_stride + head_offset;
            if half_rot > 0 {
                rope.fill_sin_cos(plan.gist_positions[i], sin_buf, cos_buf);
                rope.rotate_with_sc(&w.k_pre, &mut k_dst[dst..dst + d], sin_buf, cos_buf);
            } else {
                k_dst[dst..dst + d].copy_from_slice(&w.k_pre);
            }
            v_dst[dst..dst + d].copy_from_slice(&w.v);
            slot += 1;
        }

        for (i, r) in self.recalled.iter().enumerate() {
            let dst = slot * row_stride + head_offset;
            if half_rot > 0 {
                if i % 64 == 0 {
                    rope.fill_sin_cos(plan.recalled_start + i as f32, sin_buf, cos_buf);
                } else {
                    for k in 0..half_rot {
                        let s = sin_buf[k];
                        let c = cos_buf[k];
                        let ss = step_sin[k];
                        let sc = step_cos[k];
                        sin_buf[k] = s * sc + c * ss;
                        cos_buf[k] = c * sc - s * ss;
                    }
                }
                rope.rotate_with_sc(&r.k_pre, &mut k_dst[dst..dst + d], sin_buf, cos_buf);
            } else {
                k_dst[dst..dst + d].copy_from_slice(&r.k_pre);
            }
            v_dst[dst..dst + d].copy_from_slice(&r.v);
            slot += 1;
        }

        let mut last_delta = f32::NAN;
        for (i, b) in self.bridge.iter().enumerate() {
            let dst = slot * row_stride + head_offset;
            if half_rot > 0 {
                let delta = (plan.bridge_start + i as f32) - b.stored_pos;
                if delta != last_delta {
                    rope.fill_sin_cos(delta, sin_buf, cos_buf);
                    last_delta = delta;
                }
                rope.rotate_with_sc(&b.k_post, &mut k_dst[dst..dst + d], sin_buf, cos_buf);
            } else {
                k_dst[dst..dst + d].copy_from_slice(&b.k_post);
            }
            v_dst[dst..dst + d].copy_from_slice(&b.v);
            slot += 1;
        }

        for (i, w) in self.window.iter().enumerate() {
            let dst = slot * row_stride + head_offset;
            if half_rot > 0 {
                let delta = (plan.window_start + i as f32) - w.stored_pos;
                if delta != last_delta {
                    rope.fill_sin_cos(delta, sin_buf, cos_buf);
                    last_delta = delta;
                }
                rope.rotate_with_sc(&w.k_post, &mut k_dst[dst..dst + d], sin_buf, cos_buf);
            } else {
                k_dst[dst..dst + d].copy_from_slice(&w.k_post);
            }
            v_dst[dst..dst + d].copy_from_slice(&w.v);
            slot += 1;
        }
        // Zero any trailing slots when heads are ragged so reused buffers never leak stale KV.
        while slot < max_slots {
            let dst = slot * row_stride + head_offset;
            k_dst[dst..dst + d].fill(0.0);
            v_dst[dst..dst + d].fill(0.0);
            slot += 1;
        }
    }

    /// Materializes `[anchor][gist][recalled][bridge][window]` using `cfg.frame_span`.
    pub fn materialize_frame(
        &self,
        true_len: u64,
        cfg: &NarmerConfig,
        rope: &RopeTable,
    ) -> MaterializedFrame {
        self.materialize_frame_with(true_len, cfg, rope, false)
    }

    /// Materializes a dense contiguous frame whose query position equals `frame.len`.
    pub fn materialize_frame_dense(
        &self,
        true_len: u64,
        cfg: &NarmerConfig,
        rope: &RopeTable,
    ) -> MaterializedFrame {
        self.materialize_frame_with(true_len, cfg, rope, true)
    }

    /// Computes a compact pooled pre-RoPE key signature over the current window tail
    /// (for model-native orbital recall reranking without any external embedder).
    pub fn pooled_window_signature(&self, last_n: usize, rope: &RopeTable) -> Vec<f32> {
        let mut sig = vec![0.0_f32; self.head_dim];
        let count = self.window.len().min(last_n.max(1));
        if count == 0 {
            return sig;
        }
        let mut tmp = vec![0.0_f32; self.head_dim];
        for entry in self.window.iter().skip(self.window.len() - count) {
            rope.inverse_rotate(&entry.k_post, &mut tmp, entry.stored_pos);
            for d in 0..self.head_dim {
                sig[d] += tmp[d];
            }
        }
        let n = l2_norm(&sig);
        if n > 1e-8 {
            let inv = 1.0 / n;
            for x in &mut sig {
                *x *= inv;
            }
        }
        sig
    }

    /// Exact resident RAM bytes for this head's field state (fp16-equivalent KV storage + metadata).
    pub fn resident_bytes_fp16_equiv(&self) -> usize {
        let kv_slots = self.anchor.len()
            + self.wells.len()
            + self.recalled.len()
            + self.bridge.len()
            + self.window.len();
        // K + V in fp16 (2 bytes/elem) + per-well bookkeeping (~32 B) + codebook.
        kv_slots * self.head_dim * 2 * 2 + self.wells.len() * 32 + self.codebook.resident_bytes()
    }
}

static LN_INT_LUT: std::sync::LazyLock<[f32; 512]> = std::sync::LazyLock::new(|| {
    let mut lut = [0.0_f32; 512];
    for (i, slot) in lut.iter_mut().enumerate().skip(1) {
        *slot = (i as f32).ln();
    }
    lut
});

#[inline]
fn fast_exact_mass_ln(m_sum: f32) -> f32 {
    let idx = m_sum as usize;
    if idx < 512 && (idx as f32) == m_sum {
        LN_INT_LUT[idx]
    } else {
        m_sum.ln()
    }
}

/// Merges well `src` into `dst` using §3.1 mass-weighted centroids and sharpness preservation.
/// Returns `(alpha, beta)` such that `u_new = alpha * u_dst_old + beta * u_src_old` for exact
/// `O(N)` bilinear Gram-matrix updates.
pub(crate) fn merge_wells_in_place(dst: &mut Well, src: &Well, cfg: &NarmerConfig) -> (f32, f32) {
    let m_total = dst.mass + src.mass;
    let new_pos =
        (f64::from(dst.mass) * dst.pos + f64::from(src.mass) * src.pos) / f64::from(m_total);

    // Sharpness rule (§3.1 Maintenance): when merging a heavy blurred well with a sharp young well,
    // retain the sharper young content rather than smearing it out.
    let dst_heavy_src_young =
        dst.mass >= cfg.sharpness_mass_ratio * src.mass && src.mass <= 2.0 && dst.read_ema < 0.05;
    let src_heavy_dst_young =
        src.mass >= cfg.sharpness_mass_ratio * dst.mass && dst.mass <= 2.0 && src.read_ema < 0.05;

    let (alpha, beta) = if dst_heavy_src_young {
        dst.k_pre.copy_from_slice(&src.k_pre);
        dst.v.copy_from_slice(&src.v);
        dst.k_norm = src.k_norm;
        dst.topic_id = src.topic_id;
        dst.birth_step = src.birth_step;
        (0.0, if src.k_norm > 1e-8 { 1.0 } else { 0.0 })
    } else if src_heavy_dst_young {
        // Keep `dst`'s sharper content; only fold mass and weighted position.
        (if dst.k_norm > 1e-8 { 1.0 } else { 0.0 }, 0.0)
    } else {
        let old_nd = dst.k_norm;
        let old_ns = src.k_norm;
        let wa = dst.mass / m_total;
        let wb = src.mass / m_total;
        let mut sq = 0.0_f32;
        for d in 0..dst.k_pre.len() {
            let nk = wa * dst.k_pre[d] + wb * src.k_pre[d];
            dst.k_pre[d] = nk;
            dst.v[d] = wa * dst.v[d] + wb * src.v[d];
            sq += nk * nk;
        }
        let new_norm = sq.sqrt();
        dst.k_norm = new_norm;
        if src.mass > dst.mass {
            dst.topic_id = src.topic_id;
        }
        dst.birth_step = dst.birth_step.max(src.birth_step);
        let inv_new = if new_norm > 1e-8 { 1.0 / new_norm } else { 0.0 };
        ((wa * old_nd) * inv_new, (wb * old_ns) * inv_new)
    };

    dst.mass = m_total;
    dst.pos = new_pos;
    dst.read_ema = dst.read_ema.max(src.read_ema);
    dst.monopoly_steps = dst.monopoly_steps.max(src.monopoly_steps);
    (alpha, beta)
}

/// Multi-layer, multi-head Tier 1 field container across all global attention layers.
#[derive(Clone, Debug)]
pub struct SemanticField {
    cfg: NarmerConfig,
    rope: RopeTable,
    /// Flat `[layer * num_kv_heads + head]` array of per-head fields.
    heads: Vec<HeadField>,
    /// Token IDs treated as attention sinks and filtered during bridge absorption.
    sink_tokens: HashSet<u32>,
    /// True sequence length ingested into the field.
    true_len: u64,
    /// Optional NVMe spill file path for gist wells (`ResidencyTier::Nvme`).
    gist_spill_path: Option<PathBuf>,
    /// True when gist wells have been spilled to `gist_spill_path` and freed from host RAM.
    gist_spilled: bool,
    /// Size in bytes of the most recent NVMe gist spill file.
    gist_spill_bytes: u64,
}

impl SemanticField {
    pub fn new(cfg: NarmerConfig) -> Result<Self, crate::config::ConfigError> {
        cfg.validate()?;
        let rope = RopeTable::new(
            cfg.head_dim,
            cfg.rotary_dim,
            cfg.rope_layout,
            cfg.rope_theta,
            cfg.rope_scale,
            cfg.custom_inv_freq.as_deref(),
        );
        let total = cfg.num_global_layers * cfg.num_kv_heads;
        let heads = (0..total).map(|_| HeadField::new(&cfg)).collect();
        let gist_spill_path = cfg.gist_spill_path.clone();
        Ok(Self {
            cfg,
            rope,
            heads,
            sink_tokens: HashSet::new(),
            true_len: 0,
            gist_spill_path,
            gist_spilled: false,
            gist_spill_bytes: 0,
        })
    }

    /// Configures the NVMe spill file path for gist wells.
    pub fn set_gist_spill_path(&mut self, path: Option<PathBuf>) {
        self.gist_spill_path = path;
    }

    pub fn gist_spill_path(&self) -> Option<&Path> {
        self.gist_spill_path.as_deref()
    }

    pub fn is_gist_spilled(&self) -> bool {
        self.gist_spilled
    }

    pub fn gist_spill_bytes(&self) -> u64 {
        self.gist_spill_bytes
    }

    pub(crate) fn sink_tokens(&self) -> &HashSet<u32> {
        &self.sink_tokens
    }

    /// Sets the logical chronological token length (used when Tier 1 runs externally on GPU via `ZeroCopyField`).
    pub fn set_true_len(&mut self, true_len: u64) {
        self.true_len = true_len;
    }

    /// Spills all per-head gist wells to `path` on NVMe and releases host RAM for wells + Gram caches.
    pub fn spill_gist_to_nvme(&mut self, path: &Path) -> io::Result<u64> {
        if self.gist_spilled {
            let all_empty = self.heads.iter().all(|h| h.wells.is_empty());
            if all_empty && self.gist_spill_path.as_deref() == Some(path) {
                return Ok(self.gist_spill_bytes);
            }
            if all_empty {
                self.load_gist_from_nvme()?;
            }
        }
        let tuples: Vec<(&[Well], u64, u64, u64)> =
            self.heads.iter().map(HeadField::spill_tuple).collect();
        let bytes = save_gist_pools(path, self.cfg.head_dim, &tuples, self.cfg.gist_spill_bf16)?;
        for head in &mut self.heads {
            head.release_gist_ram();
        }
        self.gist_spill_path = Some(path.to_path_buf());
        self.gist_spilled = true;
        self.gist_spill_bytes = bytes;
        Ok(bytes)
    }

    /// Reloads gist wells from NVMe into host RAM when currently spilled. No-op if already resident.
    pub fn load_gist_from_nvme(&mut self) -> io::Result<()> {
        if !self.gist_spilled {
            return Ok(());
        }
        let path = self.gist_spill_path.as_deref().ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "gist spill path not configured")
        })?;
        let snaps = load_gist_pools(path, self.cfg.head_dim, self.heads.len())?;
        for (head, snap) in self.heads.iter_mut().zip(snaps) {
            head.restore_gist_wells(snap);
        }
        self.gist_spilled = false;
        Ok(())
    }

    /// Ensures gist wells are resident in host RAM (reloading from NVMe if spilled).
    pub fn ensure_gist_resident(&mut self) -> io::Result<()> {
        self.load_gist_from_nvme()
    }

    pub fn config(&self) -> &NarmerConfig {
        &self.cfg
    }

    pub fn rope(&self) -> &RopeTable {
        &self.rope
    }

    pub fn true_len(&self) -> u64 {
        self.true_len
    }

    /// Registers tokenizer IDs (punctuation, BOS/EOS, chat-template markup) to filter during absorption.
    pub fn register_sink_tokens(&mut self, ids: &[u32]) {
        self.sink_tokens.extend(ids.iter().copied());
    }

    pub fn is_sink_token(&self, id: u32) -> bool {
        self.sink_tokens.contains(&id)
    }

    #[inline]
    fn idx(&self, layer: usize, kv_head: usize) -> usize {
        layer * self.cfg.num_kv_heads + kv_head
    }

    pub fn head(&self, layer: usize, kv_head: usize) -> &HeadField {
        &self.heads[self.idx(layer, kv_head)]
    }

    pub fn head_mut(&mut self, layer: usize, kv_head: usize) -> &mut HeadField {
        let i = self.idx(layer, kv_head);
        &mut self.heads[i]
    }

    /// Ingests one anchor token across all `(layer, kv_head)` slices.
    /// `k_post` and `v` are laid out `[num_global_layers * num_kv_heads * head_dim]`.
    pub fn push_anchor_token(&mut self, k_post: &[f32], v: &[f32], stored_pos: f32) {
        let d = self.cfg.head_dim;
        let true_pos = self.true_len;
        let cap = self.cfg.anchor_cap;
        for (h_idx, head) in self.heads.iter_mut().enumerate() {
            let off = h_idx * d;
            head.push_anchor(
                &k_post[off..off + d],
                &v[off..off + d],
                stored_pos,
                true_pos,
                &self.rope,
                cap,
            );
        }
        self.true_len += 1;
    }

    /// Ingests one token across all global layers and KV heads.
    /// `k_post` and `v` are laid out `[num_global_layers * num_kv_heads * head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_token(&mut self, k_post: &[f32], v: &[f32], stored_pos: f32, token_id: u32) {
        if self.gist_spilled {
            let _ = self.load_gist_from_nvme();
        }
        let d = self.cfg.head_dim;
        let true_pos = self.true_len;
        let is_sink = self.sink_tokens.contains(&token_id);
        for (h_idx, head) in self.heads.iter_mut().enumerate() {
            let off = h_idx * d;
            head.push_token(
                &k_post[off..off + d],
                &v[off..off + d],
                stored_pos,
                true_pos,
                token_id,
                is_sink,
                &self.cfg,
                &self.rope,
            );
        }
        self.true_len += 1;
    }

    /// Ingests a batch of tokens across all global layers and KV heads in parallel across heads.
    ///
    /// Bit-exact equivalent to calling `push_token` sequentially for each item in the batch,
    /// while parallelizing per-head bridge absorption and centroid merging across CPU threads.
    pub fn push_token_batch(
        &mut self,
        ks: &[&[f32]],
        vs: &[&[f32]],
        stored_positions: &[f32],
        token_ids: &[u32],
    ) {
        let count = token_ids.len();
        debug_assert_eq!(ks.len(), count);
        debug_assert_eq!(vs.len(), count);
        debug_assert_eq!(stored_positions.len(), count);
        if count == 0 {
            return;
        }
        if self.gist_spilled {
            let _ = self.load_gist_from_nvme();
        }
        let d = self.cfg.head_dim;
        let base_true_pos = self.true_len;
        let sinks: Vec<bool> = token_ids
            .iter()
            .map(|id| self.sink_tokens.contains(id))
            .collect();
        let cfg = &self.cfg;
        let rope = &self.rope;

        if self.heads.len() > 1 && count >= 16 {
            std::thread::scope(|s| {
                for (h_idx, head) in self.heads.iter_mut().enumerate() {
                    let off = h_idx * d;
                    let sinks_ref = &sinks;
                    s.spawn(move || {
                        for i in 0..count {
                            head.push_token(
                                &ks[i][off..off + d],
                                &vs[i][off..off + d],
                                stored_positions[i],
                                base_true_pos + i as u64,
                                token_ids[i],
                                sinks_ref[i],
                                cfg,
                                rope,
                            );
                        }
                    });
                }
            });
        } else {
            for (h_idx, head) in self.heads.iter_mut().enumerate() {
                let off = h_idx * d;
                for i in 0..count {
                    head.push_token(
                        &ks[i][off..off + d],
                        &vs[i][off..off + d],
                        stored_positions[i],
                        base_true_pos + i as u64,
                        token_ids[i],
                        sinks[i],
                        cfg,
                        rope,
                    );
                }
            }
        }
        self.true_len += count as u64;
    }

    /// Ingests a batch of tokens directly from per-layer contiguous GPU downloads
    /// (`layer_ks[l]` and `layer_vs[l]` each have shape `[count * num_kv_heads * head_dim]`)
    /// with zero intermediate per-token transpose allocations.
    pub fn push_token_batch_planar(
        &mut self,
        layer_ks: &[&[f32]],
        layer_vs: &[&[f32]],
        stored_positions: &[f32],
        token_ids: &[u32],
    ) {
        self.push_token_batch_planar_inner(layer_ks, layer_vs, stored_positions, token_ids, false);
    }

    /// Ingests a planar batch into `[window]` -> `[bridge]` without running CPU `merge_to_budget`.
    /// Follow with `drain_bridges_unmerged()` + GPU batched compaction (`narmer-gpu`).
    pub fn push_token_batch_planar_deferred(
        &mut self,
        layer_ks: &[&[f32]],
        layer_vs: &[&[f32]],
        stored_positions: &[f32],
        token_ids: &[u32],
    ) {
        self.push_token_batch_planar_inner(layer_ks, layer_vs, stored_positions, token_ids, true);
    }

    fn push_token_batch_planar_inner(
        &mut self,
        layer_ks: &[&[f32]],
        layer_vs: &[&[f32]],
        stored_positions: &[f32],
        token_ids: &[u32],
        deferred: bool,
    ) {
        let count = token_ids.len();
        assert_eq!(layer_ks.len(), self.cfg.num_global_layers);
        assert_eq!(layer_vs.len(), self.cfg.num_global_layers);
        assert_eq!(stored_positions.len(), count);
        if count == 0 {
            return;
        }
        let d = self.cfg.head_dim;
        let kv_heads = self.cfg.num_kv_heads;
        let row_w = kv_heads * d;
        let expected_elems = count * row_w;
        for l in 0..self.cfg.num_global_layers {
            assert!(
                layer_ks[l].len() >= expected_elems && layer_vs[l].len() >= expected_elems,
                "planar batch slice too short at layer {l}: k={}, v={}, needed={expected_elems}",
                layer_ks[l].len(),
                layer_vs[l].len()
            );
        }
        if !deferred && self.gist_spilled {
            let _ = self.load_gist_from_nvme();
        }
        let base_true_pos = self.true_len;
        let has_sinks = !self.sink_tokens.is_empty();
        let sinks: Vec<bool> = if has_sinks {
            token_ids
                .iter()
                .map(|id| self.sink_tokens.contains(id))
                .collect()
        } else {
            Vec::new()
        };
        let cfg = &self.cfg;
        let rope = &self.rope;

        let run_head = |h_idx: usize, head: &mut HeadField, sinks_ref: &[bool]| {
            let l_idx = h_idx / kv_heads;
            let h = h_idx % kv_heads;
            let lk = layer_ks[l_idx];
            let lv = layer_vs[l_idx];
            let h_off = h * d;
            for i in 0..count {
                let off = i * row_w + h_off;
                let is_sink = has_sinks && sinks_ref[i];
                if deferred {
                    head.push_token_deferred(
                        &lk[off..off + d],
                        &lv[off..off + d],
                        stored_positions[i],
                        base_true_pos + i as u64,
                        token_ids[i],
                        is_sink,
                        cfg,
                    );
                } else {
                    head.push_token(
                        &lk[off..off + d],
                        &lv[off..off + d],
                        stored_positions[i],
                        base_true_pos + i as u64,
                        token_ids[i],
                        is_sink,
                        cfg,
                        rope,
                    );
                }
            }
        };

        if self.heads.len() > 1 && count >= 16 {
            let num_heads = self.heads.len();
            let sinks_ref = sinks.as_slice();
            if !deferred && count >= 128 && num_heads > crate::pool::thread_count() {
                // Long CPU compaction batch with more heads than physical cores: run all
                // independent heads in one SMT wave so none spill into a second wave.
                std::thread::scope(|s| {
                    for (h_idx, head) in self.heads.iter_mut().enumerate() {
                        s.spawn(move || {
                            run_head(h_idx, head, sinks_ref);
                        });
                    }
                });
            } else {
                let heads_ptr = self.heads.as_mut_ptr() as usize;
                crate::pool::parallel_for(num_heads, |h_idx| {
                    // SAFETY: Each `h_idx` accesses a distinct `HeadField` element in `self.heads`.
                    let head = unsafe { &mut *(heads_ptr as *mut HeadField).add(h_idx) };
                    run_head(h_idx, head, sinks_ref);
                });
            }
        } else {
            for (h_idx, head) in self.heads.iter_mut().enumerate() {
                run_head(h_idx, head, &sinks);
            }
        }
        self.true_len += count as u64;
    }

    /// Drains pending `[bridge]` tokens into `[wells]` across all heads without CPU merge.
    pub fn drain_bridges_unmerged(&mut self) {
        if self.gist_spilled {
            let _ = self.load_gist_from_nvme();
        }
        if self.heads.len() > 1 && self.heads.iter().any(|h| !h.bridge.is_empty()) {
            let cfg = &self.cfg;
            let rope = &self.rope;
            let heads_ptr = self.heads.as_mut_ptr() as usize;
            let num_heads = self.heads.len();
            crate::pool::parallel_for(num_heads, |h_idx| {
                // SAFETY: Each `h_idx` accesses a distinct `HeadField` element in `self.heads`.
                let head = unsafe { &mut *(heads_ptr as *mut HeadField).add(h_idx) };
                if !head.bridge.is_empty() {
                    head.drain_bridge_unmerged(cfg, rope);
                }
            });
        } else {
            for head in &mut self.heads {
                head.drain_bridge_unmerged(&self.cfg, &self.rope);
            }
        }
    }

    pub fn heads(&self) -> &[HeadField] {
        &self.heads
    }

    pub fn heads_mut(&mut self) -> &mut [HeadField] {
        &mut self.heads
    }

    /// Flushes any pending `[bridge]` tokens across all global layers & KV heads.
    pub fn flush_bridges(&mut self) {
        if self.gist_spilled {
            let _ = self.load_gist_from_nvme();
        }
        if self.heads.len() > 1 && self.heads.iter().any(|h| !h.bridge.is_empty()) {
            let cfg = &self.cfg;
            let rope = &self.rope;
            let heads_ptr = self.heads.as_mut_ptr() as usize;
            let num_heads = self.heads.len();
            crate::pool::parallel_for(num_heads, |h_idx| {
                // SAFETY: Each `h_idx` accesses a distinct `HeadField` element in `self.heads`.
                let head = unsafe { &mut *(heads_ptr as *mut HeadField).add(h_idx) };
                if !head.bridge.is_empty() {
                    head.absorb_bridge(cfg, rope);
                }
            });
        } else {
            for head in &mut self.heads {
                head.absorb_bridge(&self.cfg, &self.rope);
            }
        }
    }

    /// Clears `[recalled pool]` across all heads at turn start.
    pub fn clear_recalled(&mut self) {
        for head in &mut self.heads {
            head.clear_recalled();
        }
    }

    /// Injects one rehydrated token across all `(layer, kv_head)` slices.
    pub fn push_recalled_token(
        &mut self,
        k_post: &[f32],
        v: &[f32],
        rehydrate_pos: f32,
        true_pos: u64,
    ) {
        let d = self.cfg.head_dim;
        let cap = self.cfg.recalled_cap;
        for (h_idx, head) in self.heads.iter_mut().enumerate() {
            let off = h_idx * d;
            head.push_recalled(
                &k_post[off..off + d],
                &v[off..off + d],
                rehydrate_pos,
                true_pos,
                &self.rope,
                cap,
            );
        }
    }

    /// Materializes one `(layer, kv_head)` frame ready for attention.
    pub fn materialize_head(&self, layer: usize, kv_head: usize) -> MaterializedFrame {
        self.head(layer, kv_head)
            .materialize_frame(self.true_len, &self.cfg, &self.rope)
    }

    /// Materializes one `(layer, kv_head)` dense frame whose `query_pos == frame.len`.
    pub fn materialize_head_dense(&self, layer: usize, kv_head: usize) -> MaterializedFrame {
        self.head(layer, kv_head)
            .materialize_frame_dense(self.true_len, &self.cfg, &self.rope)
    }

    /// Materializes dense frames for every `(layer, kv_head)` in flat `[layer * num_kv_heads + head]` order.
    pub fn materialize_all_dense(&self) -> Vec<MaterializedFrame> {
        if self.heads.len() <= 1 {
            return self
                .heads
                .iter()
                .map(|h| h.materialize_frame_dense(self.true_len, &self.cfg, &self.rope))
                .collect();
        }
        let true_len = self.true_len;
        let cfg = &self.cfg;
        let rope = &self.rope;
        std::thread::scope(|s| {
            let handles: Vec<_> = self
                .heads
                .iter()
                .map(|h| s.spawn(move || h.materialize_frame_dense(true_len, cfg, rope)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("materialize worker panicked"))
                .collect()
        })
    }

    /// Materializes dense frames across all global layers in parallel into caller-provided
    /// reusable per-layer buffers (`layer_k[l]` and `layer_v[l]`), eliminating repeated `mmap`
    /// allocations and kernel page-fault overhead across turns. Returns `n_slots`.
    pub fn materialize_layers_dense_interleaved_into(
        &self,
        layer_k: &mut [Vec<f32>],
        layer_v: &mut [Vec<f32>],
    ) -> usize {
        let num_layers = self.cfg.num_global_layers;
        assert_eq!(layer_k.len(), num_layers);
        assert_eq!(layer_v.len(), num_layers);
        let kv_heads = self.cfg.num_kv_heads;
        let d = self.cfg.head_dim;
        let row_w = kv_heads * d;
        let n_slots = self
            .heads
            .iter()
            .map(HeadField::total_slots)
            .max()
            .unwrap_or(0);
        let needed = n_slots * row_w;
        if n_slots == 0 || num_layers == 0 {
            for l in 0..num_layers {
                layer_k[l].clear();
                layer_v[l].clear();
            }
            return 0;
        }

        let lk_ptr = layer_k.as_mut_ptr() as usize;
        let lv_ptr = layer_v.as_mut_ptr() as usize;
        let needs_resize = layer_k.iter().any(|b| b.len() != needed)
            || layer_v.iter().any(|b| b.len() != needed);
        if needs_resize {
            crate::pool::parallel_for(num_layers, |l| {
                let bk = unsafe { &mut *(lk_ptr as *mut Vec<f32>).add(l) };
                let bv = unsafe { &mut *(lv_ptr as *mut Vec<f32>).add(l) };
                if bk.len() != needed {
                    bk.resize(needed, 0.0);
                }
                if bv.len() != needed {
                    bv.resize(needed, 0.0);
                }
            });
        }

        let true_len = self.true_len;
        let rope = &self.rope;
        crate::pool::parallel_for(num_layers, |l| {
            // SAFETY: Each `l` owns `layer_k[l]` and `layer_v[l]` exclusively (strictly disjoint across threads).
            let k_slice = unsafe {
                let bk = &mut *(lk_ptr as *mut Vec<f32>).add(l);
                bk.as_mut_slice()
            };
            let v_slice = unsafe {
                let bv = &mut *(lv_ptr as *mut Vec<f32>).add(l);
                bv.as_mut_slice()
            };
            for h in 0..kv_heads {
                self.heads[l * kv_heads + h].materialize_dense_into_strided(
                    true_len,
                    rope,
                    k_slice,
                    v_slice,
                    h * d,
                    row_w,
                    n_slots,
                );
            }
        });
        n_slots
    }

    /// Materializes dense frames across all global layers in parallel, writing directly into
    /// `(n_slots, per_layer_k_interleaved, per_layer_v_interleaved)` with zero intermediate
    /// `MaterializedFrame` allocations or second-pass copies.
    pub fn materialize_layers_dense_interleaved(&self) -> (usize, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let num_layers = self.cfg.num_global_layers;
        let mut layer_k: Vec<Vec<f32>> = (0..num_layers).map(|_| Vec::new()).collect();
        let mut layer_v: Vec<Vec<f32>> = (0..num_layers).map(|_| Vec::new()).collect();
        let n_slots = self.materialize_layers_dense_interleaved_into(&mut layer_k, &mut layer_v);
        (n_slots, layer_k, layer_v)
    }

    /// Reports per-gist-slot attention weights for `(layer, kv_head)` to maintain read protection.
    pub fn record_attention_mass(&mut self, layer: usize, kv_head: usize, gist_weights: &[f32]) {
        if self.gist_spilled {
            let _ = self.load_gist_from_nvme();
        }
        let step = self.true_len;
        let i = self.idx(layer, kv_head);
        self.heads[i].record_attention_mass(gist_weights, step, &self.cfg);
    }

    /// Computes a lightweight pooled pre-RoPE key signature from layer 0, head 0 window tail.
    pub fn pooled_signature(&self, last_n: usize) -> Vec<f32> {
        self.heads[0].pooled_window_signature(last_n, &self.rope)
    }

    /// Total resident FP16-equivalent memory across all managed global layers and heads.
    pub fn resident_bytes_fp16_equiv(&self) -> usize {
        self.heads
            .iter()
            .map(HeadField::resident_bytes_fp16_equiv)
            .sum()
    }

    /// Total merges performed across all heads.
    pub fn total_merges(&self) -> u64 {
        self.heads.iter().map(HeadField::total_merges).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_gram_cache_matches_exact_cosine_over_long_stream() {
        let cfg = NarmerConfig {
            num_global_layers: 1,
            num_kv_heads: 1,
            head_dim: 64,
            rotary_dim: 32,
            gist_cap: 64,
            bridge_cap: 32,
            window_cap: 32,
            anchor_cap: 8,
            ..NarmerConfig::default()
        };
        let rope = RopeTable::new(
            cfg.head_dim,
            cfg.rotary_dim,
            cfg.rope_layout,
            cfg.rope_theta,
            cfg.rope_scale,
            None,
        );
        let mut head = HeadField::new(&cfg);
        let mut k = vec![0.0_f32; cfg.head_dim];
        let mut v = vec![0.0_f32; cfg.head_dim];
        for t in 0..2048usize {
            let cluster = (t / 11) % 19;
            for d in 0..cfg.head_dim {
                let phase = cluster as f32 * 0.43 + d as f32 * 0.037 + t as f32 * 0.0041;
                k[d] = phase.sin();
                v[d] = phase.cos();
            }
            head.push_token(&k, &v, t as f32, t as u64, t as u32, false, &cfg, &rope);
        }
        head.absorb_bridge(&cfg, &rope);

        let n = head.wells.len();
        let s = head.sim_stride;
        let mut max_err = 0.0_f32;
        for i in 0..n {
            let ni = l2_norm(&head.wells[i].k_pre);
            assert!((ni - head.wells[i].k_norm).abs() < 1e-4);
            for j in (i + 1)..n {
                let nj = l2_norm(&head.wells[j].k_pre);
                let exact = if ni > 1e-8 && nj > 1e-8 {
                    dot_slice(&head.wells[i].k_pre, &head.wells[j].k_pre) / (ni * nj)
                } else {
                    0.0
                };
                max_err = max_err.max((head.sim_cache[i * s + j] - exact).abs());
                assert!(
                    (head.sim_cache[i * s + j] - head.sim_cache[j * s + i]).abs() < 1e-7,
                    "sim_cache asymmetry at ({i}, {j})"
                );
            }
        }
        assert!(
            max_err < 1e-5,
            "bilinear Gram cache drift too large after {} merges: {max_err}",
            head.total_merges
        );
    }

    #[test]
    fn materialize_layers_dense_interleaved_into_matches_dense_reference() {
        let cfg = NarmerConfig {
            num_global_layers: 4,
            num_kv_heads: 2,
            head_dim: 64,
            rotary_dim: 32,
            frame_span: 512,
            gist_cap: 32,
            recalled_cap: 64,
            bridge_cap: 16,
            window_cap: 32,
            anchor_cap: 8,
            ..NarmerConfig::default()
        };
        let mut field = SemanticField::new(cfg.clone()).unwrap();
        let row_w = cfg.num_kv_heads * cfg.head_dim;
        let total_w = cfg.num_global_layers * row_w;

        for pos in 0..4usize {
            let k: Vec<f32> = (0..total_w)
                .map(|i| ((pos * 17 + i) as f32 * 0.07).sin())
                .collect();
            let v: Vec<f32> = (0..total_w)
                .map(|i| ((pos * 13 + i) as f32 * 0.05).cos())
                .collect();
            field.push_anchor_token(&k, &v, pos as f32);
        }

        let n = 128usize;
        let ks: Vec<Vec<f32>> = (0..cfg.num_global_layers)
            .map(|l| {
                (0..n * row_w)
                    .map(|i| (((l + 1) * 31 + i) as f32 * 0.03).sin())
                    .collect()
            })
            .collect();
        let vs: Vec<Vec<f32>> = (0..cfg.num_global_layers)
            .map(|l| {
                (0..n * row_w)
                    .map(|i| (((l + 1) * 29 + i) as f32 * 0.04).cos())
                    .collect()
            })
            .collect();
        let k_refs: Vec<&[f32]> = ks.iter().map(Vec::as_slice).collect();
        let v_refs: Vec<&[f32]> = vs.iter().map(Vec::as_slice).collect();
        let pos: Vec<f32> = (0..n).map(|i| (4 + i) as f32).collect();
        let tids: Vec<u32> = (0..n).map(|i| (10 + i) as u32).collect();
        field.push_token_batch_planar(&k_refs, &v_refs, &pos, &tids);
        field.flush_bridges();

        for i in 0..24usize {
            let k: Vec<f32> = (0..total_w)
                .map(|j| ((i * 19 + j) as f32 * 0.06).sin())
                .collect();
            let v: Vec<f32> = (0..total_w)
                .map(|j| ((i * 23 + j) as f32 * 0.08).cos())
                .collect();
            field.push_recalled_token(&k, &v, (4 + i) as f32, 20 + i as u64);
        }

        let frames = field.materialize_all_dense();
        let n_ref = frames[0].len;
        let mut lk = vec![Vec::new(); cfg.num_global_layers];
        let mut lv = vec![Vec::new(); cfg.num_global_layers];

        // Run twice to exercise both fresh allocation and buffer reuse.
        for _ in 0..2 {
            let n_got = field.materialize_layers_dense_interleaved_into(&mut lk, &mut lv);
            assert_eq!(n_got, n_ref);
            for l in 0..cfg.num_global_layers {
                for slot in 0..n_ref {
                    for h in 0..cfg.num_kv_heads {
                        let f = &frames[l * cfg.num_kv_heads + h];
                        let src_off = slot * cfg.head_dim;
                        let dst_off = slot * row_w + h * cfg.head_dim;
                        assert_eq!(
                            &lk[l][dst_off..dst_off + cfg.head_dim],
                            &f.k_frame[src_off..src_off + cfg.head_dim],
                            "K mismatch at layer={l} head={h} slot={slot}"
                        );
                        assert_eq!(
                            &lv[l][dst_off..dst_off + cfg.head_dim],
                            &f.v_frame[src_off..src_off + cfg.head_dim],
                            "V mismatch at layer={l} head={h} slot={slot}"
                        );
                    }
                }
            }
        }
    }
}
