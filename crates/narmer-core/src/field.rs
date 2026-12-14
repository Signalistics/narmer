//! Tier 1: Fixed-frame semantic field with pre-RoPE mass-weighted centroid merging.
//!
//! Layout presented to attention at every step:
//!   `[anchor][gist wells][recalled pool][bridge][window]`
//! with the active query pinned at `anchor_len + frame_span` once `true_len` exceeds the frame.

use std::collections::{HashSet, VecDeque};

use crate::codebook::{TopicCodebook, dot_slice, l2_norm};
use crate::config::{NarmerConfig, OperatingMode};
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
    /// Stride for the persistent pairwise cosine-distance cache (`gist_cap + bridge_cap`).
    dist_stride: usize,
    /// Symmetric cached `1.0 - cos_sim(k_pre_i, k_pre_j)` for `0..wells.len()`.
    dist_cache: Vec<f32>,
    /// Flat contiguous unit-normalized pre-RoPE keys `[wells.len() * head_dim]` for SIMD dot products.
    k_unit_flat: Vec<f32>,
    /// Compact L1-resident SoA mirror of hot merge-cost metadata (`mass`, `read_ema`, `topic_id`).
    well_mass: Vec<f32>,
    well_read_ema: Vec<f32>,
    well_topic: Vec<u16>,
    has_nonzero_read: bool,
    /// Persistent per-row minimum merge cost and partner index across bridge flushes.
    row_best_cost: Vec<f32>,
    row_best_j: Vec<usize>,
    row_best_valid: bool,
    row_best_focus: Option<u16>,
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
            dist_stride: max_wells,
            dist_cache: vec![0.0; max_wells * max_wells],
            k_unit_flat: Vec::with_capacity(max_wells * cfg.head_dim),
            well_mass: Vec::with_capacity(max_wells),
            well_read_ema: Vec::with_capacity(max_wells),
            well_topic: Vec::with_capacity(max_wells),
            has_nonzero_read: false,
            row_best_cost: vec![f32::INFINITY; max_wells],
            row_best_j: vec![0; max_wells],
            row_best_valid: false,
            row_best_focus: None,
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
                if cfg.mode == OperatingMode::StreamingBaseline {
                    // Equal-memory streaming baseline discards tokens leaving the window.
                    self.recycle_vec(evicted.k_post);
                    self.recycle_vec(evicted.v);
                    continue;
                }
                self.bridge.push_back(evicted);
            }
        }

        if cfg.mode != OperatingMode::StreamingBaseline && self.bridge.len() >= cfg.bridge_cap {
            self.absorb_bridge(cfg, rope);
        }
    }

    /// Absorbs all pending `[bridge]` tokens into `[gist wells]` and merges back to `gist_cap`.
    pub fn absorb_bridge(&mut self, cfg: &NarmerConfig, rope: &RopeTable) {
        if self.bridge.is_empty() || cfg.mode == OperatingMode::StreamingBaseline {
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
            let k_unit_slice = &self.k_unit_flat[new_idx * self.head_dim..(new_idx + 1) * self.head_dim];
            let topic_id = self
                .codebook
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
            self.ensure_dist_capacity(self.wells.len());
            self.recompute_dist_row(new_idx);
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

        for i in 0..n {
            let w_att = gist_weights[i].max(0.0);
            let well = &mut self.wells[i];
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

    fn ensure_dist_capacity(&mut self, needed: usize) {
        if needed <= self.dist_stride {
            return;
        }
        let new_stride = needed.next_power_of_two();
        let mut new_cache = vec![0.0_f32; new_stride * new_stride];
        let old_n = self.wells.len().min(self.dist_stride);
        for i in 0..old_n {
            let src = &self.dist_cache[i * self.dist_stride..i * self.dist_stride + old_n];
            let dst = &mut new_cache[i * new_stride..i * new_stride + old_n];
            dst.copy_from_slice(src);
        }
        self.dist_stride = new_stride;
        self.dist_cache = new_cache;
    }

    fn push_k_unit(&mut self, k_pre: &[f32], k_norm: f32) {
        let start = self.k_unit_flat.len();
        self.k_unit_flat.resize(start + self.head_dim, 0.0);
        let dst = &mut self.k_unit_flat[start..start + self.head_dim];
        if k_norm > 1e-8 {
            let inv = 1.0 / k_norm;
            for d in 0..self.head_dim {
                dst[d] = k_pre[d] * inv;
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
            for i in 0..d {
                dst[i] = k_pre[i] * inv;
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

    fn recompute_dist_row(&mut self, idx: usize) {
        let n = self.wells.len();
        let s = self.dist_stride;
        let d = self.head_dim;
        self.dist_cache[idx * s + idx] = 0.0;
        let ki_off = idx * d;
        let ki_zero = self.wells[idx].k_norm <= 1e-8;
        if ki_zero {
            for j in 0..n {
                if j != idx {
                    self.dist_cache[idx * s + j] = 1.0;
                    self.dist_cache[j * s + idx] = 1.0;
                }
            }
            return;
        }
        // Borrow `k_unit_flat` immutably while mutating `dist_cache`.
        let k_unit = &self.k_unit_flat;
        let ki = &k_unit[ki_off..ki_off + d];
        for j in 0..n {
            if j == idx {
                continue;
            }
            let kj = &k_unit[j * d..(j + 1) * d];
            let cos_sim = dot_slice(ki, kj).clamp(-1.0, 1.0);
            let dist = (1.0 - cos_sim).max(0.0);
            self.dist_cache[idx * s + j] = dist;
            self.dist_cache[j * s + idx] = dist;
        }
    }

    /// Moves row/col `last_idx` into `dst_idx` in the cached cosine distance matrix
    /// after `wells.swap_remove(dst_idx)`.
    fn swap_remove_dist_row(&mut self, dst_idx: usize, last_idx: usize) {
        if dst_idx == last_idx {
            return;
        }
        let s = self.dist_stride;
        for k in 0..last_idx {
            if k == dst_idx {
                continue;
            }
            let d = self.dist_cache[last_idx * s + k];
            self.dist_cache[dst_idx * s + k] = d;
            self.dist_cache[k * s + dst_idx] = d;
        }
        self.dist_cache[dst_idx * s + dst_idx] = 0.0;
    }

    /// Merges lowest-cost pairs until `self.wells.len() <= cfg.gist_cap`,
    /// using the persistent incremental cosine-distance cache and persistent
    /// per-row minimum cache (`O(N)` per merge instead of `O(N^2)`).
    fn merge_to_budget(&mut self, cfg: &NarmerConfig, old_n: usize) {
        if self.wells.len() <= cfg.gist_cap {
            self.row_best_valid = false;
            return;
        }
        let focus_topic = self.codebook.active_focus_topic();
        let s = self.dist_stride;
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
        fn pair_cost_soa(
            dist: f32,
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
                           dist_cache: &[f32],
                           row_best_cost: &mut [f32],
                           row_best_j: &mut [usize]| {
            let mut bc = f32::INFINITY;
            let mut bj = i + 1;
            if i + 1 < n {
                let mi = well_mass[i];
                let ri = well_read[i];
                let ti = well_topic[i];
                let i_focus = u32::from(ti) == focus_topic_raw;
                let row = &dist_cache[i * s..i * s + n];
                for j in (i + 1)..n {
                    let cost = pair_cost_soa(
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
                let row = &self.dist_cache[i * s..i * s + n_init];
                let mut bc = self.row_best_cost[i];
                let mut bj = self.row_best_j[i];
                for j in old_n..n_init {
                    let cost = pair_cost_soa(
                        row[j],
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
                    &self.dist_cache,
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
                    &self.dist_cache,
                    &mut self.row_best_cost,
                    &mut self.row_best_j,
                );
            }
        }

        while self.wells.len() > cfg.gist_cap {
            let n = self.wells.len();
            let mut best_i = 0usize;
            let mut best_cost = f32::INFINITY;
            for i in 0..(n - 1) {
                let c = self.row_best_cost[i];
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
            self.swap_remove_k_unit(best_j, last_idx);
            self.swap_remove_dist_row(best_j, last_idx);

            let wi = &mut self.wells[best_i];
            merge_wells_in_place(wi, &wj, cfg);
            self.well_mass[best_i] = wi.mass;
            self.well_read_ema[best_i] = wi.read_ema;
            self.well_topic[best_i] = wi.topic_id;
            self.recycle_vec(wj.k_pre);
            self.recycle_vec(wj.v);
            self.update_k_unit(best_i);
            self.recompute_dist_row(best_i);
            self.total_merges += 1;

            let new_n = n - 1;

            compute_row(
                best_i,
                new_n,
                &self.well_mass,
                &self.well_read_ema,
                &self.well_topic,
                &self.dist_cache,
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
                    &self.dist_cache,
                    &mut self.row_best_cost,
                    &mut self.row_best_j,
                );
            }

            let m_bi = self.well_mass[best_i];
            let r_bi = self.well_read_ema[best_i];
            let t_bi = self.well_topic[best_i];
            let bi_focus = u32::from(t_bi) == focus_topic_raw;
            let has_bj = best_j < new_n;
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
                        &self.dist_cache,
                        &mut self.row_best_cost,
                        &mut self.row_best_j,
                    );
                } else {
                    let mr = self.well_mass[r];
                    let rr = self.well_read_ema[r];
                    let tr = self.well_topic[r];
                    let r_focus = u32::from(tr) == focus_topic_raw;
                    let row_off = r * s;
                    if best_i > r {
                        let c = pair_cost_soa(
                            self.dist_cache[row_off + best_i],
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
                        let c = pair_cost_soa(
                            self.dist_cache[row_off + best_j],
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
        let mut k_frame = Vec::with_capacity(total_len * d);
        let mut v_frame = Vec::with_capacity(total_len * d);
        let mut attn_bias = Vec::with_capacity(total_len);
        let mut slot_kinds = Vec::with_capacity(total_len);

        let mut k_tmp = vec![0.0_f32; d];
        let half_rot = rope.rotary_dim() / 2;
        let mut sin_buf = vec![0.0_f32; half_rot];
        let mut cos_buf = vec![1.0_f32; half_rot];
        let mut step_sin = vec![0.0_f32; half_rot];
        let mut step_cos = vec![1.0_f32; half_rot];
        if half_rot > 0 {
            rope.fill_sin_cos(1.0, &mut step_sin, &mut step_cos);
        }

        // 1. Anchor [0 .. anchor_len) — reuse pre-rotated keys directly!
        if !self.anchor.is_empty() {
            k_frame.extend_from_slice(&self.anchor_k_post);
            for a in &self.anchor {
                v_frame.extend_from_slice(&a.v);
            }
            attn_bias.resize(self.anchor.len(), 0.0);
            slot_kinds.resize(self.anchor.len(), SlotKind::Anchor);
        }

        // 2. Gist wells at mapped frame positions with log-mass additive bias
        let gist_offset = self.anchor.len();
        let gist_count = self.wells.len();
        for (i, w) in self.wells.iter().enumerate() {
            if half_rot > 0 {
                let pos = plan.gist_positions[i];
                rope.fill_sin_cos(pos, &mut sin_buf, &mut cos_buf);
                rope.rotate_with_sc(&w.k_pre, &mut k_tmp, &sin_buf, &cos_buf);
                k_frame.extend_from_slice(&k_tmp);
            } else {
                k_frame.extend_from_slice(&w.k_pre);
            }
            v_frame.extend_from_slice(&w.v);
            attn_bias.push(if w.mass > 1.0 {
                cfg.mass_bias_alpha * fast_exact_mass_ln(w.mass)
            } else {
                0.0
            });
            slot_kinds.push(SlotKind::Gist);
        }

        // 3. Ephemeral recalled pool immediately behind bridge/window (unit-step positions)
        for (i, r) in self.recalled.iter().enumerate() {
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
                rope.rotate_with_sc(&r.k_pre, &mut k_tmp, &sin_buf, &cos_buf);
                k_frame.extend_from_slice(&k_tmp);
            } else {
                k_frame.extend_from_slice(&r.k_pre);
            }
            v_frame.extend_from_slice(&r.v);
            attn_bias.push(0.0);
            slot_kinds.push(SlotKind::Recalled);
        }

        // 4. Bridge via composed RoPE shift R(x_frame - x_stored) — reuse trig across constant-delta runs
        let mut last_delta = f32::NAN;
        for (i, b) in self.bridge.iter().enumerate() {
            if half_rot > 0 {
                let delta = (plan.bridge_start + i as f32) - b.stored_pos;
                if delta != last_delta {
                    rope.fill_sin_cos(delta, &mut sin_buf, &mut cos_buf);
                    last_delta = delta;
                }
                rope.rotate_with_sc(&b.k_post, &mut k_tmp, &sin_buf, &cos_buf);
                k_frame.extend_from_slice(&k_tmp);
            } else {
                k_frame.extend_from_slice(&b.k_post);
            }
            v_frame.extend_from_slice(&b.v);
            attn_bias.push(0.0);
            slot_kinds.push(SlotKind::Bridge);
        }

        // 5. Recent exact window via composed RoPE shift R(x_frame - x_stored) — reuse trig across constant-delta runs
        for (i, w) in self.window.iter().enumerate() {
            if half_rot > 0 {
                let delta = (plan.window_start + i as f32) - w.stored_pos;
                if delta != last_delta {
                    rope.fill_sin_cos(delta, &mut sin_buf, &mut cos_buf);
                    last_delta = delta;
                }
                rope.rotate_with_sc(&w.k_post, &mut k_tmp, &sin_buf, &cos_buf);
                k_frame.extend_from_slice(&k_tmp);
            } else {
                k_frame.extend_from_slice(&w.k_post);
            }
            v_frame.extend_from_slice(&w.v);
            attn_bias.push(0.0);
            slot_kinds.push(SlotKind::Window);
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
        let kv_slots =
            self.anchor.len() + self.wells.len() + self.recalled.len() + self.bridge.len() + self.window.len();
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

/// Pairwise merge cost given a precomputed cosine distance `dist = 1 - cos(k_i, k_j)`.
#[inline]
pub(crate) fn merge_cost_from_dist(
    dist: f32,
    a: &Well,
    b: &Well,
    focus_topic: Option<u16>,
    a_focus: bool,
    cfg: &NarmerConfig,
) -> f32 {
    let mass_factor = 1.0 + cfg.lambda_mass * fast_exact_mass_ln(1.0 + a.mass + b.mass);
    let read_factor = 1.0 + cfg.lambda_read * (a.read_ema + b.read_ema);
    let topic_factor = if a.topic_id != b.topic_id {
        1.0 + cfg.lambda_topic
    } else {
        1.0
    };
    let focus_factor = if a_focus || focus_topic == Some(b.topic_id) {
        1.0 + cfg.lambda_focus
    } else {
        1.0
    };

    // Add a tiny epsilon floor so identical keys still break ties by mass/read/topic.
    (dist + 1e-5) * mass_factor * read_factor * topic_factor * focus_factor
}

/// Merges well `src` into `dst` using §3.1 mass-weighted centroids and sharpness preservation.
pub(crate) fn merge_wells_in_place(dst: &mut Well, src: &Well, cfg: &NarmerConfig) {
    let m_total = dst.mass + src.mass;
    let new_pos = (f64::from(dst.mass) * dst.pos + f64::from(src.mass) * src.pos) / f64::from(m_total);

    // Sharpness rule (§3.1 Maintenance): when merging a heavy blurred well with a sharp young well,
    // retain the sharper young content rather than smearing it out.
    let dst_heavy_src_young =
        dst.mass >= cfg.sharpness_mass_ratio * src.mass && src.mass <= 2.0 && dst.read_ema < 0.05;
    let src_heavy_dst_young =
        src.mass >= cfg.sharpness_mass_ratio * dst.mass && dst.mass <= 2.0 && src.read_ema < 0.05;

    if dst_heavy_src_young {
        dst.k_pre.copy_from_slice(&src.k_pre);
        dst.v.copy_from_slice(&src.v);
        dst.k_norm = src.k_norm;
        dst.topic_id = src.topic_id;
        dst.birth_step = src.birth_step;
    } else if src_heavy_dst_young {
        // Keep `dst`'s sharper content; only fold mass and weighted position.
    } else {
        let wa = dst.mass / m_total;
        let wb = src.mass / m_total;
        for d in 0..dst.k_pre.len() {
            dst.k_pre[d] = wa * dst.k_pre[d] + wb * src.k_pre[d];
            dst.v[d] = wa * dst.v[d] + wb * src.v[d];
        }
        dst.k_norm = l2_norm(&dst.k_pre);
        if src.mass > dst.mass {
            dst.topic_id = src.topic_id;
        }
        dst.birth_step = dst.birth_step.max(src.birth_step);
    }

    dst.mass = m_total;
    dst.pos = new_pos;
    dst.read_ema = dst.read_ema.max(src.read_ema);
    dst.monopoly_steps = dst.monopoly_steps.max(src.monopoly_steps);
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
        Ok(Self {
            cfg,
            rope,
            heads,
            sink_tokens: HashSet::new(),
            true_len: 0,
        })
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
    pub fn push_token(&mut self, k_post: &[f32], v: &[f32], stored_pos: f32, token_id: u32) {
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
        let count = token_ids.len();
        debug_assert_eq!(layer_ks.len(), self.cfg.num_global_layers);
        debug_assert_eq!(layer_vs.len(), self.cfg.num_global_layers);
        debug_assert_eq!(stored_positions.len(), count);
        if count == 0 {
            return;
        }
        let d = self.cfg.head_dim;
        let kv_heads = self.cfg.num_kv_heads;
        let row_w = kv_heads * d;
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
                    let l_idx = h_idx / kv_heads;
                    let h = h_idx % kv_heads;
                    let lk = layer_ks[l_idx];
                    let lv = layer_vs[l_idx];
                    let h_off = h * d;
                    let sinks_ref = &sinks;
                    s.spawn(move || {
                        for i in 0..count {
                            let off = i * row_w + h_off;
                            head.push_token(
                                &lk[off..off + d],
                                &lv[off..off + d],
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
                let l_idx = h_idx / kv_heads;
                let h = h_idx % kv_heads;
                let lk = layer_ks[l_idx];
                let lv = layer_vs[l_idx];
                let h_off = h * d;
                for i in 0..count {
                    let off = i * row_w + h_off;
                    head.push_token(
                        &lk[off..off + d],
                        &lv[off..off + d],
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

    /// Forces absorption of any tokens currently queued in `[bridge]` across all heads.
    pub fn flush_bridges(&mut self) {
        if self.heads.len() > 1 && self.heads.iter().any(|h| !h.bridge.is_empty()) {
            let cfg = &self.cfg;
            let rope = &self.rope;
            std::thread::scope(|s| {
                for head in &mut self.heads {
                    if !head.bridge.is_empty() {
                        s.spawn(move || {
                            head.absorb_bridge(cfg, rope);
                        });
                    }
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
    pub fn push_recalled_token(&mut self, k_post: &[f32], v: &[f32], rehydrate_pos: f32, true_pos: u64) {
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

    /// Materializes dense frames across all global layers in parallel, returning
    /// `(n_slots, per_layer_k_interleaved, per_layer_v_interleaved)` ready for direct GPU upload.
    pub fn materialize_layers_dense_interleaved(&self) -> (usize, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let frames = self.materialize_all_dense();
        let num_layers = self.cfg.num_global_layers;
        let kv_heads = self.cfg.num_kv_heads;
        let d = self.cfg.head_dim;
        let row_w = kv_heads * d;
        let n_slots = frames.first().map_or(0, |f| f.len);

        if num_layers <= 1 {
            let mut k_inter = Vec::with_capacity(n_slots * row_w);
            let mut v_inter = Vec::with_capacity(n_slots * row_w);
            for pos in 0..n_slots {
                for h in 0..kv_heads {
                    let off = pos * d;
                    k_inter.extend_from_slice(&frames[h].k_frame[off..off + d]);
                    v_inter.extend_from_slice(&frames[h].v_frame[off..off + d]);
                }
            }
            return (n_slots, vec![k_inter], vec![v_inter]);
        }

        let pairs: Vec<(Vec<f32>, Vec<f32>)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..num_layers)
                .map(|l_idx| {
                    let layer_frames = &frames[l_idx * kv_heads..(l_idx + 1) * kv_heads];
                    s.spawn(move || {
                        let mut k_inter = Vec::with_capacity(n_slots * row_w);
                        let mut v_inter = Vec::with_capacity(n_slots * row_w);
                        for pos in 0..n_slots {
                            let off = pos * d;
                            for f in layer_frames {
                                k_inter.extend_from_slice(&f.k_frame[off..off + d]);
                                v_inter.extend_from_slice(&f.v_frame[off..off + d]);
                            }
                        }
                        (k_inter, v_inter)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("interleave worker panicked"))
                .collect()
        });

        let mut layer_k = Vec::with_capacity(num_layers);
        let mut layer_v = Vec::with_capacity(num_layers);
        for (k, v) in pairs {
            layer_k.push(k);
            layer_v.push(v);
        }
        (n_slots, layer_k, layer_v)
    }

    /// Reports per-gist-slot attention weights for `(layer, kv_head)` to maintain read protection.
    pub fn record_attention_mass(&mut self, layer: usize, kv_head: usize, gist_weights: &[f32]) {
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
        self.heads.iter().map(HeadField::resident_bytes_fp16_equiv).sum()
    }

    /// Total merges performed across all heads.
    pub fn total_merges(&self) -> u64 {
        self.heads.iter().map(HeadField::total_merges).sum()
    }
}
