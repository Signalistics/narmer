//! High-level turn orchestrator implementing the §3.6 control flow.
//!
//! Coordinates Tier 1 (`SemanticField`) and Tier 2 (`OrbitalStore` + recall) while
//! delegating model-specific KV rehydration to the host engine via `Rehydrator`.

use std::collections::{HashMap, VecDeque};
use std::io;
use std::path::{Path, PathBuf};

use crate::checkpoint::{load_session_checkpoint, save_session_checkpoint};
use crate::config::{ConfigError, NarmerConfig, ResidencyTier};
use crate::field::{MaterializedFrame, SemanticField};
use crate::orbital::{
    DEFAULT_SYSTEM_SECTION_CHARS, DenseScorer, FrequencySketch, OrbitalStore, ParsedToolSchema,
    RecordPayload, RecordRole, RehydrateJob, extract_content_words, extract_tool_content_words,
    format_tool_directory, fuse_rerank_scores, is_followup_only, needs_context_enrichment,
    pack_reranked_jobs, parse_system_overflow, passes_write_gate, select_candidates_with_context,
    split_long_document, split_statements,
};

/// One rehydrated KV token returned by the engine's scratch-context forward pass.
#[derive(Clone, Debug)]
pub struct RehydratedToken {
    /// Post-RoPE keys across all global layers & KV heads: `[num_global_layers * num_kv_heads * head_dim]`.
    pub k_post: Vec<f32>,
    /// Values across all global layers & KV heads: `[num_global_layers * num_kv_heads * head_dim]`.
    pub v: Vec<f32>,
    /// Position at which this token was rotated during scratch re-prefill.
    pub rehydrate_pos: f32,
}

/// Engine callback trait for second-context KV rehydration (§3.4).
///
/// The engine pre-fills `[system_prompt][job.prev_span][job.statement]` from position 0
/// in an ephemeral scratch slot sharing the loaded model weights and returns only the
/// `(K_post, V)` slices corresponding to `job.statement`.
pub trait Rehydrator {
    fn rehydrate(&mut self, job: &RehydrateJob) -> io::Result<Vec<RehydratedToken>>;
}

/// Runtime memory and throughput telemetry snapshot.
#[derive(Clone, Copy, Debug, Default)]
pub struct SessionStats {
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

/// Result of preparing a user turn before the engine feeds its prompt tokens.
#[derive(Clone, Debug)]
pub struct TurnPrep {
    /// Selected orbital recall jobs (also rehydrated if a `Rehydrator` was supplied).
    pub recalled_jobs: Vec<RehydrateJob>,
    /// Number of rehydrated KV tokens injected into `[recalled pool]`.
    pub rehydrated_tokens: usize,
    /// Optional body/tail split if the input qualified as a long document (§3.5).
    pub long_doc_split: Option<(String, String)>,
}

/// Complete two-tier session state for one conversation or document run.
pub struct NarmerSession {
    field: SemanticField,
    orbital: OrbitalStore,
    dense_scorer: Option<Box<dyn DenseScorer + Send>>,
    freq_sketch: FrequencySketch,
    turn_id: u64,
    last_recalled_records: usize,
    last_recalled_tokens: usize,
    /// Content words from recent substantive user turns for referential follow-up enrichment.
    recent_query_terms: VecDeque<Vec<String>>,
    /// Bounded LRU cache of rehydrated KV slices keyed by `record_id`: `(last_used_turn, tokens)`.
    rehydrate_cache: HashMap<u64, (u64, Vec<RehydratedToken>)>,
    rehydrate_cache_hits: u64,
    /// Compact always-resident list of declared tool schemas indexed into Tier 2.
    tool_directory_entries: Vec<ParsedToolSchema>,
}

fn derive_gist_spill_path(spill_path: &Path) -> PathBuf {
    let mut os = spill_path.as_os_str().to_os_string();
    os.push(".gist");
    PathBuf::from(os)
}

impl NarmerSession {
    /// Creates a new session. Pass `spill_path = Some(...)` to enable disk paging under
    /// `orbital_ram_budget_bytes` (when `orbital_residency == ResidencyTier::Nvme`) and/or
    /// derive the gist NVMe spill path (when `gist_residency == ResidencyTier::Nvme`).
    pub fn new(cfg: NarmerConfig, spill_path: Option<&Path>) -> Result<Self, SessionInitError> {
        let gist_tier = cfg.gist_residency;
        let orbital_tier = cfg.orbital_residency;
        let gist_path = if gist_tier == ResidencyTier::Nvme {
            let p = cfg
                .gist_spill_path
                .clone()
                .or_else(|| spill_path.map(derive_gist_spill_path))
                .ok_or(ConfigError::MissingSpillPath("gist_residency=nvme"))?;
            Some(p)
        } else {
            cfg.gist_spill_path.clone()
        };

        let (ram, orbital_spill) = match orbital_tier {
            ResidencyTier::Sysmem => (usize::MAX, None),
            ResidencyTier::Gpu => {
                if spill_path.is_some() {
                    (cfg.orbital_ram_budget_bytes, spill_path)
                } else {
                    (usize::MAX, None)
                }
            }
            ResidencyTier::Nvme => (cfg.orbital_ram_budget_bytes, spill_path),
        };
        let disk = cfg.orbital_disk_budget_bytes;
        let freq_cap = cfg.freq_sketch_capacity;
        let mut field = SemanticField::new(cfg)?;
        field.set_gist_spill_path(gist_path);
        let orbital = OrbitalStore::new(ram, disk, orbital_spill)?;
        Ok(Self {
            field,
            orbital,
            dense_scorer: None,
            freq_sketch: FrequencySketch::new(freq_cap),
            turn_id: 0,
            last_recalled_records: 0,
            last_recalled_tokens: 0,
            recent_query_terms: VecDeque::new(),
            rehydrate_cache: HashMap::new(),
            rehydrate_cache_hits: 0,
            tool_directory_entries: Vec::new(),
        })
    }

    /// Attaches a device- or host-resident [`DenseScorer`] (e.g. `HipDenseScorer` / `CudaDenseScorer`
    /// from `narmer-gpu` for `orbital_residency == ResidencyTier::Gpu`) and uploads any existing
    /// orbital embeddings into it.
    pub fn attach_dense_scorer(
        &mut self,
        mut scorer: Box<dyn DenseScorer + Send>,
    ) -> io::Result<()> {
        for meta in self.orbital.metas() {
            if let Some(emb) = self.orbital.embedding(meta.id) {
                scorer.set_doc(meta.id as usize, emb)?;
            }
        }
        self.dense_scorer = Some(scorer);
        Ok(())
    }

    /// Returns `true` when an external [`DenseScorer`] is attached.
    pub fn has_dense_scorer(&self) -> bool {
        self.dense_scorer.is_some()
    }

    /// Sets the logical chronological token length when Tier 1 is managed externally (for example
    /// on GPU via `narmer_gpu::AnyZeroCopyField`) so Tier 2 orbital recall knows which records
    /// have aged past the live window.
    pub fn set_true_len(&mut self, true_len: u64) {
        self.field.set_true_len(true_len);
    }

    /// Advances the logical chronological token length by `delta` when Tier 1 is managed externally.
    pub fn advance_true_len(&mut self, delta: u64) {
        let next = self.field.true_len().saturating_add(delta);
        self.field.set_true_len(next);
    }

    /// Spills Tier 1 gist wells to NVMe using the configured `gist_spill_path` and frees host RAM.
    pub fn spill_gist_to_nvme(&mut self) -> io::Result<u64> {
        let path = self
            .field
            .gist_spill_path()
            .map(Path::to_path_buf)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "gist_spill_path not configured for NVMe gist spill",
                )
            })?;
        self.field.spill_gist_to_nvme(&path)
    }

    /// Ensures Tier 1 gist wells are resident in host RAM (reloading from NVMe if spilled).
    pub fn ensure_gist_resident(&mut self) -> io::Result<()> {
        self.field.ensure_gist_resident()
    }

    pub fn config(&self) -> &NarmerConfig {
        self.field.config()
    }

    pub fn field(&self) -> &SemanticField {
        &self.field
    }

    pub fn field_mut(&mut self) -> &mut SemanticField {
        &mut self.field
    }

    pub fn orbital(&self) -> &OrbitalStore {
        &self.orbital
    }

    pub fn orbital_mut(&mut self) -> &mut OrbitalStore {
        &mut self.orbital
    }

    pub fn register_sink_tokens(&mut self, ids: &[u32]) {
        self.field.register_sink_tokens(ids);
    }

    /// Feeds one anchor (system prompt) token across all global layers & KV heads.
    /// Invalidates any cached rehydrated KV slices since they were prefilled against the prior anchor.
    pub fn push_anchor_token(&mut self, k_post: &[f32], v: &[f32], stored_pos: f32) {
        self.rehydrate_cache.clear();
        self.field.push_anchor_token(k_post, v, stored_pos);
    }

    /// Clears the cross-turn rehydrated KV cache (for example, if model weights or prompt format change).
    pub fn clear_rehydrate_cache(&mut self) {
        self.rehydrate_cache.clear();
    }

    /// Number of orbital record rehydrations satisfied from the cross-turn KV cache.
    pub fn rehydrate_cache_hits(&self) -> u64 {
        self.rehydrate_cache_hits
    }

    /// Feeds one prefill/decode token into the Tier 1 field.
    pub fn push_token(&mut self, k_post: &[f32], v: &[f32], stored_pos: f32, token_id: u32) {
        self.field.push_token(k_post, v, stored_pos, token_id);
    }

    /// Feeds a batch of prefill/decode tokens into the Tier 1 field (parallelized across heads).
    pub fn push_token_batch(
        &mut self,
        ks: &[&[f32]],
        vs: &[&[f32]],
        stored_positions: &[f32],
        token_ids: &[u32],
    ) {
        self.field
            .push_token_batch(ks, vs, stored_positions, token_ids);
    }

    /// Feeds a batch of tokens directly from per-layer contiguous buffers with zero transpose.
    pub fn push_token_batch_planar(
        &mut self,
        layer_ks: &[&[f32]],
        layer_vs: &[&[f32]],
        stored_positions: &[f32],
        token_ids: &[u32],
    ) {
        self.field
            .push_token_batch_planar(layer_ks, layer_vs, stored_positions, token_ids);
    }

    /// Feeds a planar batch without running CPU `merge_to_budget` (pair with GPU batched compaction).
    pub fn push_token_batch_planar_deferred(
        &mut self,
        layer_ks: &[&[f32]],
        layer_vs: &[&[f32]],
        stored_positions: &[f32],
        token_ids: &[u32],
    ) {
        self.field.push_token_batch_planar_deferred(
            layer_ks,
            layer_vs,
            stored_positions,
            token_ids,
        );
    }

    /// Forces bridge absorption across all layers/heads.
    ///
    /// When `gist_residency == ResidencyTier::Nvme`, reloads spilled wells before merging and
    /// spills the updated gist pool back to NVMe afterwards, releasing host RAM.
    pub fn flush_bridges(&mut self) {
        self.field.flush_bridges();
        if self.field.config().gist_residency == ResidencyTier::Nvme
            && let Some(path) = self.field.gist_spill_path().map(Path::to_path_buf)
        {
            let _ = self.field.spill_gist_to_nvme(&path);
        }
    }

    /// Materializes the fixed read frame for `(layer, kv_head)`.
    pub fn materialize_head(&self, layer: usize, kv_head: usize) -> MaterializedFrame {
        self.field.materialize_head(layer, kv_head)
    }

    /// Materializes a dense contiguous frame whose `query_pos == frame.len` for dense-slot engines.
    pub fn materialize_head_dense(&self, layer: usize, kv_head: usize) -> MaterializedFrame {
        self.field.materialize_head_dense(layer, kv_head)
    }

    /// Materializes dense frames across every `(layer, kv_head)` in flat `[layer * num_kv_heads + head]` order.
    pub fn materialize_all_dense(&self) -> Vec<MaterializedFrame> {
        self.field.materialize_all_dense()
    }

    /// Materializes dense interleaved per-layer KV frames across all global layers in parallel.
    pub fn materialize_layers_dense_interleaved(&self) -> (usize, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        self.field.materialize_layers_dense_interleaved()
    }

    /// Materializes dense interleaved per-layer KV frames into caller-owned reusable buffers,
    /// avoiding repeated large allocations and page faults across turns. Returns `n_slots`.
    pub fn materialize_layers_dense_interleaved_into(
        &self,
        layer_k: &mut [Vec<f32>],
        layer_v: &mut [Vec<f32>],
    ) -> usize {
        self.field
            .materialize_layers_dense_interleaved_into(layer_k, layer_v)
    }

    /// Records per-gist-slot attention weights for `(layer, kv_head)`.
    pub fn record_attention_mass(&mut self, layer: usize, kv_head: usize, gist_weights: &[f32]) {
        self.field
            .record_attention_mass(layer, kv_head, gist_weights);
    }

    /// Step 1 of §3.6: Prepares a user turn before the engine pre-fills the user's text.
    ///
    /// - Clears the previous turn's `[recalled pool]`.
    /// - Detects long documents (`body, tail = split(text)`).
    /// - Runs orbital recall selection on the query/tail (unless `FieldOnly` / `StreamingBaseline`).
    /// - Calls `rehydrator` (if provided) to rebuild K/V in original context and inject them into `[recalled pool]`.
    pub fn begin_user_turn(
        &mut self,
        user_text: &str,
        rehydrator: Option<&mut dyn Rehydrator>,
    ) -> io::Result<TurnPrep> {
        self.begin_user_turn_with_embedding(user_text, None, rehydrator)
    }

    /// Assesses lexical and dense recall confidence for `user_text` without mutating session
    /// state. Returns `needs_query_expansion = true` when the query stem has out-of-vocabulary
    /// term(s) and weak semantic/lexical grounding (`peak_dense_cos < 0.55` when dense embeddings
    /// are supplied).
    pub fn recall_confidence(
        &self,
        user_text: &str,
        query_embeddings: &[(&[f32], f32)],
    ) -> crate::orbital::RecallConfidence {
        let cfg = self.field.config();
        if !cfg.mode.uses_orbital() {
            return crate::orbital::RecallConfidence::default();
        }
        let query_text = split_long_document(user_text, cfg.long_doc_min_tokens)
            .map(|(_, t)| t)
            .unwrap_or(user_text);
        let live_span = (cfg.window_cap + cfg.bridge_cap) as u64;
        let window_floor = self.field.true_len().saturating_sub(live_span);
        crate::orbital::assess_recall_confidence(
            &self.orbital,
            query_text,
            query_embeddings,
            window_floor,
        )
    }

    /// Hybrid variant of [`Self::begin_user_turn`] that fuses an optional dense query embedding
    /// with BM25 and entity-graph recall via Reciprocal Rank Fusion.
    pub fn begin_user_turn_with_embedding(
        &mut self,
        user_text: &str,
        query_embedding: Option<&[f32]>,
        rehydrator: Option<&mut dyn Rehydrator>,
    ) -> io::Result<TurnPrep> {
        let single = query_embedding.map(|e| [(e, 1.0_f32)]);
        let slice: &[(&[f32], f32)] = match &single {
            Some(arr) => arr.as_slice(),
            None => &[],
        };
        self.begin_user_turn_with_embeddings(user_text, slice, rehydrator)
    }

    /// Multi-query hybrid variant of [`Self::begin_user_turn`] fusing multiple weighted dense query
    /// embeddings (e.g., main question + multiple-choice options) with BM25 via RRF.
    pub fn begin_user_turn_with_embeddings(
        &mut self,
        user_text: &str,
        query_embeddings: &[(&[f32], f32)],
        rehydrator: Option<&mut dyn Rehydrator>,
    ) -> io::Result<TurnPrep> {
        self.begin_user_turn_with_reranker(user_text, query_embeddings, rehydrator, 0, |_| None)
    }

    /// Multi-query hybrid recall with an optional Stage-2 cross-encoder reranker callback.
    ///
    /// When `rerank_pool > 0` and `rerank_fn` returns `Some(logits)` aligned with the candidate
    /// passages, the cross-encoder logits are fused via [`fuse_rerank_scores`] before Stage-5
    /// MMR diversity and token-budget packing. Returning `None` falls back to pure Stage-4 recall.
    pub fn begin_user_turn_with_reranker<F>(
        &mut self,
        user_text: &str,
        query_embeddings: &[(&[f32], f32)],
        mut rehydrator: Option<&mut dyn Rehydrator>,
        rerank_pool: usize,
        rerank_fn: F,
    ) -> io::Result<TurnPrep>
    where
        F: FnOnce(&[&str]) -> Option<Vec<f32>>,
    {
        self.turn_id += 1;
        self.field.clear_recalled();
        self.last_recalled_records = 0;
        self.last_recalled_tokens = 0;

        let cfg = self.field.config().clone();
        if !cfg.mode.uses_orbital() {
            return Ok(TurnPrep {
                recalled_jobs: Vec::new(),
                rehydrated_tokens: 0,
                long_doc_split: None,
            });
        }

        let long_doc_split = split_long_document(user_text, cfg.long_doc_min_tokens)
            .map(|(b, t)| (b.to_string(), t.to_string()));
        let query_text = long_doc_split
            .as_ref()
            .map(|(_, t)| t.as_str())
            .unwrap_or(user_text);

        let live_span = (cfg.window_cap + cfg.bridge_cap) as u64;
        let q_sig = self.field.pooled_signature(32);
        let q_sig_opt = q_sig.iter().any(|&x| x != 0.0).then_some(q_sig.as_slice());

        // Blend damped terms from prior 1-2 turns on short/referential follow-up queries.
        let mut ctx_terms: Vec<String> = Vec::new();
        if cfg.recall_context_turns > 0
            && !self.recent_query_terms.is_empty()
            && needs_context_enrichment(query_text)
        {
            for prev in &self.recent_query_terms {
                ctx_terms.extend(prev.iter().cloned());
            }
        }

        let pool = if rerank_pool > 0 {
            rerank_pool.max(cfg.recall_max_records)
        } else {
            (cfg.recall_max_records * 6).max(64)
        };
        let (mut candidates, hybrid_active) = select_candidates_with_context(
            &mut self.orbital,
            query_text,
            &ctx_terms,
            q_sig_opt,
            query_embeddings,
            self.field.true_len(),
            live_span,
            self.turn_id,
            &cfg,
            pool,
            self.dense_scorer
                .as_deref_mut()
                .map(|s| s as &mut dyn DenseScorer),
        )?;

        if cfg.recall_context_turns > 0 && !is_followup_only(query_text) {
            let mut terms = extract_content_words(query_text);
            terms.truncate(24);
            if !terms.is_empty() {
                self.recent_query_terms.push_back(terms);
                while self.recent_query_terms.len() > cfg.recall_context_turns {
                    self.recent_query_terms.pop_front();
                }
            }
        }

        if rerank_pool > 0 && candidates.len() > 1 {
            let texts: Vec<&str> = candidates.iter().map(|j| j.statement.as_str()).collect();
            if let Some(logits) = rerank_fn(&texts)
                && logits.len() == candidates.len()
            {
                fuse_rerank_scores(&self.orbital, &mut candidates, &logits);
            }
        }

        let jobs = pack_reranked_jobs(&self.orbital, candidates, hybrid_active, &cfg);

        let mut injected = 0usize;
        if let Some(ref mut reh) = rehydrator {
            let cache_cap = cfg.recall_kv_cache_cap;
            for job in &jobs {
                if injected >= cfg.recalled_cap {
                    break;
                }
                if cache_cap > 0
                    && let Some((last_used, cached_toks)) =
                        self.rehydrate_cache.get_mut(&job.record_id)
                {
                    *last_used = self.turn_id;
                    self.rehydrate_cache_hits += 1;
                    for tok in cached_toks.iter() {
                        if injected >= cfg.recalled_cap {
                            break;
                        }
                        self.field.push_recalled_token(
                            &tok.k_post,
                            &tok.v,
                            tok.rehydrate_pos,
                            job.true_pos,
                        );
                        injected += 1;
                    }
                    continue;
                }

                let toks = reh.rehydrate(job)?;
                for tok in &toks {
                    if injected >= cfg.recalled_cap {
                        break;
                    }
                    self.field.push_recalled_token(
                        &tok.k_post,
                        &tok.v,
                        tok.rehydrate_pos,
                        job.true_pos,
                    );
                    injected += 1;
                }
                if cache_cap > 0 && !toks.is_empty() {
                    if self.rehydrate_cache.len() >= cache_cap
                        && !self.rehydrate_cache.contains_key(&job.record_id)
                        && let Some((&lru_id, _)) = self
                            .rehydrate_cache
                            .iter()
                            .min_by_key(|(_, (used, _))| *used)
                    {
                        self.rehydrate_cache.remove(&lru_id);
                    }
                    self.rehydrate_cache
                        .insert(job.record_id, (self.turn_id, toks));
                }
            }
        }

        self.last_recalled_records = jobs.len();
        self.last_recalled_tokens = injected;

        Ok(TurnPrep {
            recalled_jobs: jobs,
            rehydrated_tokens: injected,
            long_doc_split,
        })
    }

    /// Step 2 of §3.6: Ingests a user turn (or long document body) into orbital memory
    /// after the engine pre-fills it, applying the surprisal write gates and paging cold records to disk.
    ///
    /// `token_surprisals` is optional per-token `-ln p(tok)` aligned roughly over `turn_text`.
    pub fn commit_user_turn_memory(
        &mut self,
        turn_text: &str,
        turn_start_true_pos: u64,
        timestamp_day: i32,
        token_surprisals: Option<&[f32]>,
        emit_freq_summary: bool,
    ) -> io::Result<usize> {
        self.commit_turn_memory_with_role_and_embedder(
            turn_text,
            RecordRole::User,
            turn_start_true_pos,
            timestamp_day,
            token_surprisals,
            emit_freq_summary,
            |_| Ok(Vec::new()),
        )
    }

    /// Ingests an assistant turn (agreed decisions, plans, generated code, answers) into orbital
    /// memory tagged with [`RecordRole::Assistant`].
    pub fn commit_assistant_turn_memory(
        &mut self,
        turn_text: &str,
        turn_start_true_pos: u64,
        timestamp_day: i32,
        token_surprisals: Option<&[f32]>,
    ) -> io::Result<usize> {
        self.commit_turn_memory_with_role_and_embedder(
            turn_text,
            RecordRole::Assistant,
            turn_start_true_pos,
            timestamp_day,
            token_surprisals,
            false,
            |_| Ok(Vec::new()),
        )
    }

    /// Ingests a tool output into orbital memory tagged with [`RecordRole::Tool`].
    pub fn commit_tool_output_memory(
        &mut self,
        tool_text: &str,
        turn_start_true_pos: u64,
        timestamp_day: i32,
    ) -> io::Result<usize> {
        self.commit_turn_memory_with_role_and_embedder(
            tool_text,
            RecordRole::Tool,
            turn_start_true_pos,
            timestamp_day,
            None,
            false,
            |_| Ok(Vec::new()),
        )
    }

    /// Ingests a turn tagged with an explicit [`RecordRole`] into orbital memory.
    pub fn commit_turn_memory_with_role(
        &mut self,
        turn_text: &str,
        role: RecordRole,
        turn_start_true_pos: u64,
        timestamp_day: i32,
        token_surprisals: Option<&[f32]>,
        emit_freq_summary: bool,
    ) -> io::Result<usize> {
        self.commit_turn_memory_with_role_and_embedder(
            turn_text,
            role,
            turn_start_true_pos,
            timestamp_day,
            token_surprisals,
            emit_freq_summary,
            |_| Ok(Vec::new()),
        )
    }

    /// Hybrid variant of [`Self::commit_user_turn_memory`] that calls `embed_batch` once for
    /// all accepted statements so a host engine can attach dense semantic vectors in a single batch.
    pub fn commit_user_turn_memory_with_embedder<F>(
        &mut self,
        turn_text: &str,
        turn_start_true_pos: u64,
        timestamp_day: i32,
        token_surprisals: Option<&[f32]>,
        emit_freq_summary: bool,
        embed_batch: F,
    ) -> io::Result<usize>
    where
        F: FnMut(&[&str]) -> io::Result<Vec<Vec<f32>>>,
    {
        self.commit_turn_memory_with_role_and_embedder(
            turn_text,
            RecordRole::User,
            turn_start_true_pos,
            timestamp_day,
            token_surprisals,
            emit_freq_summary,
            embed_batch,
        )
    }

    /// Role-tagged hybrid turn commit with batched dense embedding callback.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_turn_memory_with_role_and_embedder<F>(
        &mut self,
        turn_text: &str,
        role: RecordRole,
        turn_start_true_pos: u64,
        timestamp_day: i32,
        token_surprisals: Option<&[f32]>,
        emit_freq_summary: bool,
        mut embed_batch: F,
    ) -> io::Result<usize>
    where
        F: FnMut(&[&str]) -> io::Result<Vec<Vec<f32>>>,
    {
        let cfg = self.field.config().clone();
        if !cfg.mode.uses_orbital() {
            return Ok(0);
        }

        let units = split_statements(turn_text, cfg.prev_span_max_chars);
        let key_sig = self.field.pooled_signature(32);
        let total_bytes = turn_text.len().max(1);
        let mut stored = 0usize;

        if emit_freq_summary {
            self.freq_sketch.clear();
            self.freq_sketch.ingest_text(turn_text);
        }

        let mut accepted = Vec::new();
        for unit in units {
            let unit_nlls = token_surprisals.and_then(|nlls| {
                if nlls.is_empty() {
                    return None;
                }
                let s = (unit.byte_start * nlls.len()) / total_bytes;
                let e = ((unit.byte_end * nlls.len()) / total_bytes)
                    .max(s + 1)
                    .min(nlls.len());
                Some(&nlls[s..e])
            });

            if !cfg.orbital_store_all && !passes_write_gate(&unit, unit_nlls, &cfg) {
                continue;
            }
            if unit.content_words.is_empty() {
                continue;
            }
            accepted.push(unit);
        }

        let embeddings = if accepted.is_empty() {
            Vec::new()
        } else {
            let refs: Vec<&str> = accepted.iter().map(|u| u.text.as_str()).collect();
            embed_batch(&refs)?
        };

        for (idx, unit) in accepted.into_iter().enumerate() {
            let approx_tok_offset = (unit.byte_start as u64) / 4;
            let payload = RecordPayload {
                statement: unit.text,
                turn_text: String::new(),
                prev_span: unit.prev_span,
                key_sig: key_sig.clone(),
            };
            let emb = embeddings.get(idx).map(Vec::as_slice);
            let rec_id = self.orbital.insert_with_role_and_embedding(
                payload,
                &unit.content_words,
                unit.entities,
                unit.subject_key,
                turn_start_true_pos + approx_tok_offset,
                self.turn_id,
                timestamp_day,
                role,
                false,
                emb,
            );
            if let (Some(scorer), Some(norm_emb)) =
                (self.dense_scorer.as_mut(), self.orbital.embedding(rec_id))
            {
                scorer.set_doc(rec_id as usize, norm_emb)?;
            }
            stored += 1;
        }

        if emit_freq_summary && let Some(summary) = self.freq_sketch.summary_statement(16) {
            let words = crate::orbital::extract_content_words(&summary);
            self.orbital.insert(
                RecordPayload {
                    statement: summary,
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig,
                },
                &words,
                Vec::new(),
                Some("document frequency summary".to_string()),
                self.field.true_len(),
                self.turn_id,
                timestamp_day,
                true,
            );
            stored += 1;
        }

        // Page cold payloads out to disk when over RAM budget (§3.3 / §3.6).
        self.orbital.enforce_ram_budget()?;
        Ok(stored)
    }

    /// Indexes one pre-chunked document passage directly into Tier 2 orbital memory
    /// with optional dense semantic embedding (bypasses sentence splitting and write-gate drops).
    pub fn commit_passage(
        &mut self,
        text: &str,
        prev_span: &str,
        true_pos: u64,
        timestamp_day: i32,
        embedding: Option<&[f32]>,
    ) -> io::Result<Option<u64>> {
        self.commit_record_inner(
            text,
            prev_span,
            true_pos,
            timestamp_day,
            RecordRole::Document,
            false,
            embedding,
        )
    }

    /// Indexes a whole-document summary or structured-data profile record (`is_summary = true`)
    /// into Tier 2 orbital memory so global/aggregation queries always have access to exact
    /// document-wide statistics regardless of document length.
    pub fn commit_summary(
        &mut self,
        text: &str,
        true_pos: u64,
        timestamp_day: i32,
        embedding: Option<&[f32]>,
    ) -> io::Result<Option<u64>> {
        self.commit_record_inner(
            text,
            "",
            true_pos,
            timestamp_day,
            RecordRole::Document,
            true,
            embedding,
        )
    }

    /// Indexes one atomic tool/function JSON declaration (`RecordRole::ToolSchema`) directly into
    /// Tier 2 orbital memory (bypassing NLL surprisal gating and sentence splitting) so declared
    /// tools that overflow `anchor_cap` remain verbatim-recallable starting on Turn 1.
    pub fn commit_tool_schema(
        &mut self,
        name: &str,
        schema_json: &str,
        true_pos: u64,
        embedding: Option<&[f32]>,
    ) -> io::Result<Option<u64>> {
        let cfg = self.field.config().clone();
        if !cfg.mode.uses_orbital() {
            return Ok(None);
        }
        let trimmed = schema_json.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let parsed = crate::orbital::system::parse_tool_json_object(trimmed);
        let eff_name = if !name.trim().is_empty() {
            name.trim().to_string()
        } else {
            parsed
                .as_ref()
                .map(|p| p.name.clone())
                .unwrap_or_else(|| "tool".to_string())
        };
        let description = parsed.map(|p| p.description).unwrap_or_default();
        let content_words = extract_tool_content_words(&eff_name, trimmed);
        let mut entities = vec![eff_name.to_ascii_lowercase()];
        let (extra_ents, _, _) = crate::orbital::gate::extract_entities_and_cues(trimmed);
        for e in extra_ents {
            if !entities.contains(&e) {
                entities.push(e);
            }
        }
        let key_sig = self.field.pooled_signature(32);
        let payload = RecordPayload {
            statement: trimmed.to_string(),
            turn_text: String::new(),
            prev_span: format!("Tool: {eff_name}"),
            key_sig,
        };
        let id = self.orbital.insert_with_role_and_embedding(
            payload,
            &content_words,
            entities,
            None,
            true_pos,
            self.turn_id,
            0,
            RecordRole::ToolSchema,
            false,
            embedding,
        );
        if let (Some(scorer), Some(norm_emb)) =
            (self.dense_scorer.as_mut(), self.orbital.embedding(id))
        {
            scorer.set_doc(id as usize, norm_emb)?;
        }
        if !self
            .tool_directory_entries
            .iter()
            .any(|t| t.name == eff_name)
        {
            self.tool_directory_entries.push(ParsedToolSchema {
                name: eff_name,
                description,
                raw_schema: trimmed.to_string(),
            });
        }
        self.orbital.enforce_ram_budget()?;
        Ok(Some(id))
    }

    /// Segments a spilled system/developer preamble (including `<tools>...</tools>` JSON schemas
    /// and markdown instruction sections that overflowed `anchor_cap`) and commits every tool
    /// schema (`RecordRole::ToolSchema`) and instruction section (`RecordRole::System`) to Tier 2.
    pub fn commit_system_overflow(
        &mut self,
        overflow_text: &str,
        overflow_start_true_pos: u64,
    ) -> io::Result<usize> {
        self.commit_system_overflow_with_embedder(overflow_text, overflow_start_true_pos, |_| {
            Ok(Vec::new())
        })
    }

    /// Hybrid variant of [`Self::commit_system_overflow`] that calls `embed_batch` once for all
    /// extracted tool schemas and system sections so dense semantic recall works on cold Turn 1.
    pub fn commit_system_overflow_with_embedder<F>(
        &mut self,
        overflow_text: &str,
        overflow_start_true_pos: u64,
        mut embed_batch: F,
    ) -> io::Result<usize>
    where
        F: FnMut(&[&str]) -> io::Result<Vec<Vec<f32>>>,
    {
        let cfg = self.field.config().clone();
        if !cfg.mode.uses_orbital() {
            return Ok(0);
        }
        let split = parse_system_overflow(overflow_text, DEFAULT_SYSTEM_SECTION_CHARS);
        let total_items = split.tool_schemas.len() + split.system_sections.len();
        if total_items == 0 {
            return Ok(0);
        }

        // Embed tool schemas (as clean `name: description\nschema` strings) + system sections in one batch.
        let mut embed_inputs: Vec<String> = Vec::with_capacity(total_items);
        for t in &split.tool_schemas {
            if t.description.is_empty() {
                embed_inputs.push(format!("{}\n{}", t.name, t.raw_schema));
            } else {
                embed_inputs.push(format!("{}: {}\n{}", t.name, t.description, t.raw_schema));
            }
        }
        for s in &split.system_sections {
            embed_inputs.push(s.clone());
        }
        let refs: Vec<&str> = embed_inputs.iter().map(String::as_str).collect();
        let embeddings = embed_batch(&refs)?;

        let mut stored = 0usize;
        let mut pos_cursor = overflow_start_true_pos;
        for (idx, tool) in split.tool_schemas.into_iter().enumerate() {
            let emb = embeddings.get(idx).map(Vec::as_slice);
            let approx_toks = (tool.raw_schema.len() / 4).max(1) as u64;
            if self
                .commit_tool_schema(&tool.name, &tool.raw_schema, pos_cursor, emb)?
                .is_some()
            {
                stored += 1;
            }
            pos_cursor = pos_cursor.saturating_add(approx_toks);
        }

        let sec_offset = embed_inputs.len() - split.system_sections.len();
        for (idx, sec) in split.system_sections.into_iter().enumerate() {
            let emb = embeddings.get(sec_offset + idx).map(Vec::as_slice);
            let approx_toks = (sec.len() / 4).max(1) as u64;
            if self
                .commit_record_inner(
                    &sec,
                    "",
                    pos_cursor,
                    0,
                    RecordRole::System,
                    false,
                    emb,
                )?
                .is_some()
            {
                stored += 1;
            }
            pos_cursor = pos_cursor.saturating_add(approx_toks);
        }
        Ok(stored)
    }

    /// Returns a compact one-line-per-tool directory for all declared `ToolSchema` records
    /// indexed into this session, suitable for pinning inside `[anchor]`.
    pub fn tool_directory(&self, max_chars: usize) -> String {
        format_tool_directory(&self.tool_directory_entries, max_chars)
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_record_inner(
        &mut self,
        text: &str,
        prev_span: &str,
        true_pos: u64,
        timestamp_day: i32,
        role: RecordRole,
        is_summary: bool,
        embedding: Option<&[f32]>,
    ) -> io::Result<Option<u64>> {
        let cfg = self.field.config().clone();
        if !cfg.mode.uses_orbital() {
            return Ok(None);
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let content_words = crate::orbital::extract_content_words(trimmed);
        let (entities, subject_key, _) = crate::orbital::gate::extract_entities_and_cues(trimmed);
        let key_sig = self.field.pooled_signature(32);
        let payload = RecordPayload {
            statement: trimmed.to_string(),
            turn_text: String::new(),
            prev_span: prev_span.to_string(),
            key_sig,
        };
        let id = self.orbital.insert_with_role_and_embedding(
            payload,
            &content_words,
            entities,
            subject_key,
            true_pos,
            self.turn_id,
            timestamp_day,
            role,
            is_summary,
            embedding,
        );
        if let (Some(scorer), Some(norm_emb)) =
            (self.dense_scorer.as_mut(), self.orbital.embedding(id))
        {
            scorer.set_doc(id as usize, norm_emb)?;
        }
        self.orbital.enforce_ram_budget()?;
        Ok(Some(id))
    }

    /// Saves a full self-contained `NMS1` binary checkpoint of this session (Tier 1 anchor,
    /// gist wells, bridge, window, codebook + Tier 2 orbital records, payloads, embeddings,
    /// and conversational context) atomically to `path`.
    pub fn save_checkpoint(&mut self, path: &Path) -> io::Result<u64> {
        save_session_checkpoint(
            path,
            &mut self.field,
            &mut self.orbital,
            self.turn_id,
            self.rehydrate_cache_hits,
            &self.recent_query_terms,
        )
    }

    /// Restores a previously saved `NMS1` session checkpoint from `path` with the given `cfg`
    /// and optional new `spill_path`, validating model geometry before restoring state.
    pub fn load_checkpoint(
        path: &Path,
        cfg: NarmerConfig,
        spill_path: Option<&Path>,
    ) -> Result<Self, SessionInitError> {
        let mut session = Self::new(cfg.clone(), spill_path)?;
        let meta = load_session_checkpoint(path, &cfg, &mut session.field, &mut session.orbital)?;
        session.turn_id = meta.turn_id;
        session.rehydrate_cache_hits = meta.rehydrate_cache_hits;
        session.recent_query_terms = meta.recent_query_terms;
        let tool_ids: Vec<u64> = session
            .orbital
            .metas()
            .iter()
            .filter(|m| m.role == RecordRole::ToolSchema)
            .map(|m| m.id)
            .collect();
        for id in tool_ids {
            if session.orbital.ensure_loaded(id, session.turn_id).is_ok()
                && let Some(rec) = session.orbital.get_loaded(id)
                && let Some(parsed) =
                    crate::orbital::system::parse_tool_json_object(&rec.payload.statement)
            {
                session.tool_directory_entries.push(parsed);
            }
        }
        Ok(session)
    }

    /// Returns a snapshot of current memory footprint and counters.
    pub fn stats(&self) -> SessionStats {
        SessionStats {
            true_len: self.field.true_len(),
            turns: self.turn_id,
            field_resident_bytes_fp16: self.field.resident_bytes_fp16_equiv(),
            gist_spill_bytes: self.field.gist_spill_bytes(),
            gist_spilled: self.field.is_gist_spilled(),
            orbital_ram_bytes: self.orbital.resident_ram_bytes(),
            orbital_hot_payload_bytes: self.orbital.hot_payload_bytes(),
            orbital_disk_bytes: self.orbital.disk_bytes(),
            orbital_records: self.orbital.len(),
            orbital_evicted_records: self.orbital.evicted_records(),
            total_merges: self.field.total_merges(),
            last_recalled_records: self.last_recalled_records,
            last_recalled_tokens: self.last_recalled_tokens,
            rehydrate_cache_hits: self.rehydrate_cache_hits,
        }
    }
}

/// Errors returned when constructing a `NarmerSession`.
#[derive(Debug)]
pub enum SessionInitError {
    Config(ConfigError),
    Io(io::Error),
}

impl From<ConfigError> for SessionInitError {
    fn from(e: ConfigError) -> Self {
        Self::Config(e)
    }
}

impl From<io::Error> for SessionInitError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl std::fmt::Display for SessionInitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config(e) => write!(f, "config error: {e}"),
            Self::Io(e) => write!(f, "io error: {e}"),
        }
    }
}

impl std::error::Error for SessionInitError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{NarmerConfig, OperatingMode, ResidencyTier};

    #[test]
    fn system_and_tool_schema_overflow_recalls_verbatim_on_cold_turn_1() {
        let cfg = NarmerConfig {
            mode: OperatingMode::FieldAndOrbital,
            num_global_layers: 1,
            num_kv_heads: 1,
            head_dim: 16,
            rotary_dim: 8,
            anchor_cap: 128,
            gist_cap: 64,
            recalled_cap: 512,
            bridge_cap: 96,
            window_cap: 384,
            frame_span: 1536,
            orbital_residency: ResidencyTier::Sysmem,
            ..NarmerConfig::default()
        };
        let mut session = NarmerSession::new(cfg.clone(), None).expect("session init");

        let overflow = r#"# Workspace Rules
Never emit localhost links when serving LAN users. Use https://example.internal.

<tools>
{"type":"function","function":{"name":"bash","description":"Execute a shell command in the workspace.","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout_ms":{"type":"integer"}},"required":["command"]}}}
{"type":"function","function":{"name":"comfyui_generate","description":"Generate images via local ComfyUI workflow pipelines.","parameters":{"type":"object","properties":{"prompt":{"type":"string"},"width":{"type":"integer"},"height":{"type":"integer"},"seed":{"type":"integer"}},"required":["prompt"]}}}
{"type":"function","function":{"name":"sql_query","description":"Run read-only SQL queries against analytics tables.","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}
</tools>

# Deployment Guidelines
Always verify unit tests and clippy before tagging a release.
"#;

        let stored = session
            .commit_system_overflow(overflow, 128)
            .expect("commit_system_overflow");
        assert!(stored >= 5, "expected 3 tools + >=2 system sections, got {stored}");

        // Compact tool directory stays tiny for anchor pinning.
        let dir = session.tool_directory(512);
        assert!(dir.contains("- bash:"));
        assert!(dir.contains("- comfyui_generate:"));
        assert!(dir.contains("- sql_query:"));

        // Case A: Cold Turn-1 after 16,089-token prefill spilled past anchor_cap.
        session.set_true_len(16_089);
        let prep = session
            .begin_user_turn("Please generate a cyberpunk cat picture using ComfyUI.", None)
            .expect("turn 1 recall");
        assert!(
            !prep.recalled_jobs.is_empty(),
            "expected non-empty Turn-1 tool recall"
        );
        assert!(
            prep.recalled_jobs
                .iter()
                .any(|j| j.role == RecordRole::ToolSchema && j.statement.contains("\"comfyui_generate\"")),
            "expected exact comfyui_generate JSON schema in Turn-1 recall: {:?}",
            prep.recalled_jobs
        );

        // Case B: Cold Turn-1 even if caller did not advance true_len yet (window_floor == 0).
        let mut session_cold = NarmerSession::new(cfg.clone(), None).expect("cold session");
        session_cold
            .commit_system_overflow(overflow, 128)
            .expect("commit_system_overflow cold");
        let prep_cold = session_cold
            .begin_user_turn("Run a shell command with bash to check disk space.", None)
            .expect("cold turn 1 recall");
        assert!(
            prep_cold
                .recalled_jobs
                .iter()
                .any(|j| j.role == RecordRole::ToolSchema && j.statement.contains("\"bash\"")),
            "expected bash schema even when true_len == 0: {:?}",
            prep_cold.recalled_jobs
        );

        // Case C: Checkpoint save/load preserves tool_directory().
        let ckpt = std::env::temp_dir().join("narmer_issue3_tool_dir_test.nms1");
        session.save_checkpoint(&ckpt).expect("save checkpoint");
        let restored = NarmerSession::load_checkpoint(&ckpt, cfg, None).expect("load checkpoint");
        let _ = std::fs::remove_file(&ckpt);
        let restored_dir = restored.tool_directory(512);
        assert!(restored_dir.contains("- comfyui_generate:"));
        assert!(restored_dir.contains("- bash:"));
    }
}
