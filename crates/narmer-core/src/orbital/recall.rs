//! Orbital recall selection: IDF/BM25 rarity, multi-hop entity & variable-chain expansion,
//! update/history awareness, and optional model-native key-signature reranking (§3.4).

use std::collections::{HashMap, HashSet};
use std::io;

use crate::codebook::dot_slice;
use crate::config::NarmerConfig;
use crate::orbital::gate::{extract_content_words, is_followup_only};
use crate::orbital::store::{
    OrbitalStore, RecordMeta, RecordRole, normalize_l2_vec, score_slab_parallel,
};

#[inline]
fn is_recall_eligible(meta: &RecordMeta, window_floor: u64) -> bool {
    meta.true_pos < window_floor
        || meta.is_summary
        || (meta.role.is_system_overflow() && window_floor == 0)
}

/// Device- or host-resident dense similarity scorer (`Q @ D^T`) for orbital recall.
///
/// Implementations (such as `HipDenseScorer` / `CudaDenseScorer` in `narmer-gpu`) keep
/// unit-normalized document embeddings resident on the active accelerator and score
/// batched query vectors (including the corpus hubness centroid) in a single launch.
pub trait DenseScorer {
    /// Stores or updates one unit-normalized document embedding at slot `doc_id`.
    fn set_doc(&mut self, doc_id: usize, emb: &[f32]) -> io::Result<()>;

    /// Computes dot products `[queries.len() * doc_count]` in row-major `[q][d]` order.
    fn score_batch(&mut self, queries: &[&[f32]], doc_count: usize) -> io::Result<Vec<f32>>;
}

/// One selected record packaged for engine-side contextual KV rehydration.
#[derive(Clone, Debug)]
pub struct RehydrateJob {
    pub record_id: u64,
    pub prev_span: String,
    pub statement: String,
    pub true_pos: u64,
    pub timestamp_day: i32,
    pub role: RecordRole,
    pub score: f32,
    pub is_retired: bool,
}

impl RehydrateJob {
    /// Formats a single recalled record with chronological day, role, and supersession framing
    /// suitable for single-pass scratch-slot rehydration.
    pub fn format_line(&self) -> String {
        let mut out = String::with_capacity(self.statement.len() + self.prev_span.len() + 48);
        out.push('[');
        if self.timestamp_day > 0 {
            out.push_str("Day ");
            out.push_str(&self.timestamp_day.to_string());
            out.push_str(" | ");
        }
        out.push_str(self.role.as_label());
        if self.is_retired {
            out.push_str(" | SUPERSEDED");
        }
        out.push_str("] ");
        let prev = self.prev_span.trim();
        let stmt = self.statement.trim();
        if self.role != RecordRole::ToolSchema
            && !prev.is_empty()
            && prev != stmt
            && !stmt.contains(prev)
        {
            out.push_str(prev);
            out.push(' ');
        }
        out.push_str(stmt);
        out
    }
}

/// Formats a batch of recalled jobs into a single chronologically ordered block with role and
/// supersession headers for joint scratch-slot rehydration.
pub fn format_rehydrate_block(jobs: &[RehydrateJob]) -> String {
    if jobs.is_empty() {
        return String::new();
    }
    let mut ordered: Vec<&RehydrateJob> = jobs.iter().collect();
    ordered.sort_by_key(|j| (j.true_pos, j.record_id));
    let mut out = String::new();
    for (idx, job) in ordered.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(&job.format_line());
    }
    out
}

/// Selects orbital records relevant to `query_text`, faults paged candidates from disk,
/// and returns budgeted `RehydrateJob` items ready for second-context KV rehydration.
#[allow(clippy::too_many_arguments)]
pub fn select_for_recall(
    store: &mut OrbitalStore,
    query_text: &str,
    query_key_sig: Option<&[f32]>,
    true_len: u64,
    live_recent_span: u64,
    current_turn: u64,
    cfg: &NarmerConfig,
) -> io::Result<Vec<RehydrateJob>> {
    select_for_recall_hybrid(
        store,
        query_text,
        query_key_sig,
        None,
        true_len,
        live_recent_span,
        current_turn,
        cfg,
    )
}

/// Hybrid orbital recall combining lexical BM25, optional dense semantic embeddings (via RRF),
/// multi-hop entity & update-chain expansion, and optional model-native key-signature reranking.
///
/// When `query_embedding` is `None` or the store holds no embeddings, this behaves identically
/// to [`select_for_recall`].
#[allow(clippy::too_many_arguments)]
pub fn select_for_recall_hybrid(
    store: &mut OrbitalStore,
    query_text: &str,
    query_key_sig: Option<&[f32]>,
    query_embedding: Option<&[f32]>,
    true_len: u64,
    live_recent_span: u64,
    current_turn: u64,
    cfg: &NarmerConfig,
) -> io::Result<Vec<RehydrateJob>> {
    let single = query_embedding.map(|e| [(e, 1.0_f32)]);
    let slice: &[(&[f32], f32)] = match &single {
        Some(arr) => arr.as_slice(),
        None => &[],
    };
    select_for_recall_multi_query(
        store,
        query_text,
        query_key_sig,
        slice,
        true_len,
        live_recent_span,
        current_turn,
        cfg,
    )
}

/// Multi-query hybrid orbital recall fusing lexical BM25 with one or more weighted dense query
/// embeddings via Reciprocal Rank Fusion, plus multi-hop entity/supersede & adjacent-excerpt
/// continuity expansion.
#[allow(clippy::too_many_arguments)]
pub fn select_for_recall_multi_query(
    store: &mut OrbitalStore,
    query_text: &str,
    query_key_sig: Option<&[f32]>,
    query_embeddings: &[(&[f32], f32)],
    true_len: u64,
    live_recent_span: u64,
    current_turn: u64,
    cfg: &NarmerConfig,
) -> io::Result<Vec<RehydrateJob>> {
    let (ranked, hybrid_active) = select_candidates_inner(
        store,
        query_text,
        query_key_sig,
        query_embeddings,
        true_len,
        live_recent_span,
        current_turn,
        cfg,
        (cfg.recall_max_records * 6).max(64),
        None,
        &[],
    )?;
    Ok(pack_reranked_jobs(store, ranked, hybrid_active, cfg))
}

/// Runs Stages 1–4 of hybrid orbital recall (BM25, dual-channel raw + centered dense RRF,
/// multi-hop expansion, disk faulting, and Stage-4 reranking) and returns up to `max_candidates`
/// ranked [`RehydrateJob`] items ready for optional Stage-2 cross-encoder reranking followed by
/// [`fuse_rerank_scores`] + [`pack_reranked_jobs`].
#[allow(clippy::too_many_arguments)]
pub fn select_candidates_for_rerank(
    store: &mut OrbitalStore,
    query_text: &str,
    query_key_sig: Option<&[f32]>,
    query_embeddings: &[(&[f32], f32)],
    true_len: u64,
    live_recent_span: u64,
    current_turn: u64,
    cfg: &NarmerConfig,
    max_candidates: usize,
) -> io::Result<(Vec<RehydrateJob>, bool)> {
    select_candidates_inner(
        store,
        query_text,
        query_key_sig,
        query_embeddings,
        true_len,
        live_recent_span,
        current_turn,
        cfg,
        max_candidates.max(cfg.recall_max_records),
        None,
        &[],
    )
}

/// Variant of [`select_candidates_for_rerank`] that delegates Stage-1B dense similarity
/// scoring (`Q @ D^T` and document-centroid hubness projections) to an optional device-resident
/// [`DenseScorer`] (e.g. GPU VRAM scorer from `narmer-gpu`).
#[allow(clippy::too_many_arguments)]
pub fn select_candidates_with_scorer(
    store: &mut OrbitalStore,
    query_text: &str,
    query_key_sig: Option<&[f32]>,
    query_embeddings: &[(&[f32], f32)],
    true_len: u64,
    live_recent_span: u64,
    current_turn: u64,
    cfg: &NarmerConfig,
    max_candidates: usize,
    scorer: Option<&mut dyn DenseScorer>,
) -> io::Result<(Vec<RehydrateJob>, bool)> {
    select_candidates_inner(
        store,
        query_text,
        query_key_sig,
        query_embeddings,
        true_len,
        live_recent_span,
        current_turn,
        cfg,
        max_candidates.max(cfg.recall_max_records),
        scorer,
        &[],
    )
}

/// Variant of [`select_candidates_with_scorer`] that also accepts damped cross-turn
/// `context_terms` (content words from prior user turns) to enrich referential follow-ups.
#[allow(clippy::too_many_arguments)]
pub fn select_candidates_with_context(
    store: &mut OrbitalStore,
    query_text: &str,
    context_terms: &[String],
    query_key_sig: Option<&[f32]>,
    query_embeddings: &[(&[f32], f32)],
    true_len: u64,
    live_recent_span: u64,
    current_turn: u64,
    cfg: &NarmerConfig,
    max_candidates: usize,
    scorer: Option<&mut dyn DenseScorer>,
) -> io::Result<(Vec<RehydrateJob>, bool)> {
    select_candidates_inner(
        store,
        query_text,
        query_key_sig,
        query_embeddings,
        true_len,
        live_recent_span,
        current_turn,
        cfg,
        max_candidates.max(cfg.recall_max_records),
        scorer,
        context_terms,
    )
}

struct LexicalStageResult {
    scores: HashMap<u64, f32>,
    matched_terms: HashMap<u64, usize>,
    matched_idf: HashMap<u64, f32>,
    query_total_idf: f32,
}

/// Stage 1A: Okapi BM25 lexical scoring + query-IDF coverage + damped cross-turn context terms.
#[allow(clippy::too_many_arguments)]
fn score_stage1a_lexical(
    store: &OrbitalStore,
    query_words: &[String],
    context_terms: &[String],
    window_floor: u64,
    asks_aggregation: bool,
) -> LexicalStageResult {
    let n_docs = store.len().max(1) as f32;
    let avg_dl = store.avg_content_words();
    let bm25_k1 = 1.2_f32;
    let bm25_b = 0.65_f32;

    let mut lex_scores: HashMap<u64, f32> = HashMap::new();
    let mut matched_terms: HashMap<u64, usize> = HashMap::new();
    let mut matched_idf: HashMap<u64, f32> = HashMap::new();
    let max_term_idf = ((n_docs + 0.5) / 0.5 + 1.0).ln().max(0.1);
    let mut query_term_idfs: Vec<f32> = Vec::with_capacity(query_words.len());
    let mut seen_q_words: HashSet<&str> = HashSet::with_capacity(query_words.len());

    for word in query_words {
        if !seen_q_words.insert(word.as_str()) {
            continue;
        }
        let Some(postings) = store.inverted_postings(word) else {
            query_term_idfs.push(max_term_idf * 0.75);
            continue;
        };
        let df = postings.len() as f32;
        let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.1);
        query_term_idfs.push(idf);
        for &(rec_id, tf) in postings {
            let Some(meta) = store.meta(rec_id) else {
                continue;
            };
            if !is_recall_eligible(meta, window_floor) {
                continue;
            }
            let tf_f = f32::from(tf);
            let dl = meta.content_word_count.max(1) as f32;
            let tf_sat = (tf_f * (bm25_k1 + 1.0))
                / (tf_f + bm25_k1 * (1.0 - bm25_b + bm25_b * (dl / avg_dl)));
            *lex_scores.entry(rec_id).or_insert(0.0) += idf * tf_sat;
            *matched_terms.entry(rec_id).or_insert(0) += 1;
            *matched_idf.entry(rec_id).or_insert(0.0) += idf;
        }
    }

    query_term_idfs.sort_by(|a, b| b.total_cmp(a));
    let query_total_idf = query_term_idfs.iter().take(6).sum::<f32>().max(1.0);

    if !context_terms.is_empty() {
        let mut seen_ctx: HashSet<&str> = HashSet::with_capacity(context_terms.len());
        for word in context_terms {
            if seen_q_words.contains(word.as_str()) || !seen_ctx.insert(word.as_str()) {
                continue;
            }
            let Some(postings) = store.inverted_postings(word) else {
                continue;
            };
            let df = postings.len() as f32;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.1);
            for &(rec_id, tf) in postings {
                let Some(meta) = store.meta(rec_id) else {
                    continue;
                };
                if !is_recall_eligible(meta, window_floor) {
                    continue;
                }
                let tf_f = f32::from(tf);
                let dl = meta.content_word_count.max(1) as f32;
                let tf_sat = (tf_f * (bm25_k1 + 1.0))
                    / (tf_f + bm25_k1 * (1.0 - bm25_b + bm25_b * (dl / avg_dl)));
                *lex_scores.entry(rec_id).or_insert(0.0) += 0.35 * idf * tf_sat;
                *matched_idf.entry(rec_id).or_insert(0.0) += 0.35 * idf;
            }
        }
    }

    if asks_aggregation {
        for meta in store.metas() {
            if meta.is_summary {
                *lex_scores.entry(meta.id).or_insert(0.0) += 18.0;
            }
        }
    }

    LexicalStageResult {
        scores: lex_scores,
        matched_terms,
        matched_idf,
        query_total_idf,
    }
}

type RankedDenseLists = Vec<(f32, Vec<(u64, f32)>)>;

/// Stage 1B: Dual-channel raw + document-centroid hubness-removed dense semantic search.
fn score_stage1b_dense(
    store: &mut OrbitalStore,
    q_embs_norm: &[(Vec<f32>, f32)],
    window_floor: u64,
    pool_cap: usize,
    cfg: &NarmerConfig,
    scorer: Option<&mut dyn DenseScorer>,
) -> (RankedDenseLists, RankedDenseLists) {
    if q_embs_norm.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let hub_beta = 0.95_f32;
    let doc_count = store.len();

    // Fast path: CPU-native parallel 4-row SIMD over the contiguous embedding slab with
    // lazily cached corpus-centroid projections (zero redundant centroid scans across turns/queries).
    let (slab_dim, _, _, is_uniform) = store.emb_slab_info();
    let all_match_slab = scorer.is_none()
        && is_uniform
        && slab_dim > 0
        && q_embs_norm.iter().all(|(v, _)| v.len() == slab_dim);

    if all_match_slab {
        store.refresh_centroid_cache(hub_beta);
        let (dim, emb_slab, emb_slot, _) = store.emb_slab_info();
        let num_slots = emb_slab.len() / dim;
        let centroid_cached = store.cached_centroid();
        let metas = store.metas();
        let mut raw_scores = vec![0.0_f32; num_slots];

        let mut sem_lists = Vec::with_capacity(q_embs_norm.len());
        let mut centered_lists = Vec::with_capacity(q_embs_norm.len());
        let min_cos = cfg.recall_min_semantic_cosine;

        for (q_vec, q_weight) in q_embs_norm {
            score_slab_parallel(q_vec, emb_slab, dim, &mut raw_scores);

            let mut ranked_raw: Vec<(u64, f32)> = Vec::new();
            let mut ranked_ctr: Vec<(u64, f32)> = Vec::new();

            if let Some((c_unit, c_dots)) = centroid_cached {
                let h_q = dot_slice(q_vec, c_unit).clamp(-1.0, 1.0);
                let inv_q_denom = 1.0 / (1.0 - hub_beta * h_q * h_q).max(1e-4).sqrt();
                let beta_hq = hub_beta * h_q;
                for meta in metas {
                    if !is_recall_eligible(meta, window_floor) {
                        continue;
                    }
                    let slot = emb_slot[meta.id as usize];
                    if slot == u32::MAX {
                        continue;
                    }
                    let s_idx = slot as usize;
                    let raw_cos = raw_scores[s_idx].clamp(-1.0, 1.0);
                    if raw_cos >= min_cos {
                        ranked_raw.push((meta.id, raw_cos));
                    }
                    let (h_e, inv_e_denom) = c_dots[s_idx];
                    let centered =
                        ((raw_cos - beta_hq * h_e) * (inv_q_denom * inv_e_denom)).clamp(-1.0, 1.0);
                    if raw_cos >= min_cos || centered >= 0.14 {
                        ranked_ctr.push((meta.id, centered));
                    }
                }
            } else {
                for meta in metas {
                    if !is_recall_eligible(meta, window_floor) {
                        continue;
                    }
                    let slot = emb_slot[meta.id as usize];
                    if slot == u32::MAX {
                        continue;
                    }
                    let raw_cos = raw_scores[slot as usize].clamp(-1.0, 1.0);
                    if raw_cos >= min_cos {
                        ranked_raw.push((meta.id, raw_cos));
                    }
                }
            }

            let cmp_desc = |a: &(u64, f32), b: &(u64, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
            if ranked_raw.len() > pool_cap {
                ranked_raw.select_nth_unstable_by(pool_cap, cmp_desc);
                ranked_raw.truncate(pool_cap);
            }
            ranked_raw.sort_unstable_by(cmp_desc);
            if !ranked_raw.is_empty() {
                sem_lists.push((*q_weight, ranked_raw));
            }
            if !ranked_ctr.is_empty() {
                if ranked_ctr.len() > pool_cap {
                    ranked_ctr.select_nth_unstable_by(pool_cap, cmp_desc);
                    ranked_ctr.truncate(pool_cap);
                }
                ranked_ctr.sort_unstable_by(cmp_desc);
                centered_lists.push((*q_weight, ranked_ctr));
            }
        }
        return (sem_lists, centered_lists);
    }

    let centroid = store.embedding_centroid_unit();

    let mut batched_scores: Option<(Vec<f32>, Option<usize>)> = None;
    if let Some(sc) = scorer {
        let q_dim = q_embs_norm[0].0.len();
        if q_embs_norm.iter().all(|(v, _)| v.len() == q_dim) {
            let mut batch_q: Vec<&[f32]> = q_embs_norm.iter().map(|(v, _)| v.as_slice()).collect();
            let centroid_row = if let Some(ref c) = centroid
                && c.len() == q_dim
            {
                let row = batch_q.len();
                batch_q.push(c.as_slice());
                Some(row)
            } else {
                None
            };
            if let Ok(mat) = sc.score_batch(&batch_q, doc_count)
                && mat.len() == batch_q.len() * doc_count
            {
                batched_scores = Some((mat, centroid_row));
            }
        }
    }

    let mut sem_lists = Vec::with_capacity(q_embs_norm.len());
    let mut centered_lists = Vec::with_capacity(q_embs_norm.len());
    for (qi, (q_vec, q_weight)) in q_embs_norm.iter().enumerate() {
        let use_centroid = centroid.as_ref().filter(|c| c.len() == q_vec.len());
        let h_q = use_centroid.map_or(0.0, |c| dot_slice(q_vec, c).clamp(-1.0, 1.0));
        let q_denom = (1.0 - hub_beta * h_q * h_q).max(1e-4).sqrt();

        let mut ranked_raw: Vec<(u64, f32)> = Vec::new();
        let mut ranked_ctr: Vec<(u64, f32)> = Vec::new();
        for meta in store.metas() {
            if !is_recall_eligible(meta, window_floor) {
                continue;
            }
            let Some(rec_emb) = store.embedding(meta.id) else {
                continue;
            };
            if rec_emb.len() != q_vec.len() {
                continue;
            }
            let d_idx = meta.id as usize;
            let raw_cos = if let Some((ref mat, _)) = batched_scores {
                mat[qi * doc_count + d_idx].clamp(-1.0, 1.0)
            } else {
                dot_slice(q_vec, rec_emb).clamp(-1.0, 1.0)
            };
            if raw_cos >= cfg.recall_min_semantic_cosine {
                ranked_raw.push((meta.id, raw_cos));
            }
            if let Some(c) = use_centroid {
                let h_e = if let Some((ref mat, Some(c_row))) = batched_scores {
                    mat[c_row * doc_count + d_idx].clamp(-1.0, 1.0)
                } else {
                    dot_slice(rec_emb, c).clamp(-1.0, 1.0)
                };
                let e_denom = (1.0 - hub_beta * h_e * h_e).max(1e-4).sqrt();
                let centered =
                    ((raw_cos - hub_beta * h_q * h_e) / (q_denom * e_denom)).clamp(-1.0, 1.0);
                if raw_cos >= cfg.recall_min_semantic_cosine || centered >= 0.14 {
                    ranked_ctr.push((meta.id, centered));
                }
            }
        }
        ranked_raw.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked_raw.truncate(pool_cap);
        if !ranked_raw.is_empty() {
            sem_lists.push((*q_weight, ranked_raw));
        }
        if !ranked_ctr.is_empty() {
            ranked_ctr.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ranked_ctr.truncate(pool_cap);
            centered_lists.push((*q_weight, ranked_ctr));
        }
    }
    (sem_lists, centered_lists)
}

struct FusionStageResult {
    scores: HashMap<u64, f32>,
    lex_conf_map: HashMap<u64, f32>,
    matched_terms: HashMap<u64, usize>,
    hybrid_active: bool,
}

/// Stage 1C: Confidence-gated Reciprocal Rank Fusion combining lexical BM25 and dense lists.
fn fuse_stage1c_rrf(
    lex: LexicalStageResult,
    sem_lists: &RankedDenseLists,
    centered_lists: &RankedDenseLists,
    pool_cap: usize,
    cfg: &NarmerConfig,
) -> FusionStageResult {
    let hybrid_active = !sem_lists.is_empty();
    let mut lex_conf_map: HashMap<u64, f32> = HashMap::new();
    if !hybrid_active {
        return FusionStageResult {
            scores: lex.scores,
            lex_conf_map,
            matched_terms: lex.matched_terms,
            hybrid_active: false,
        };
    }

    let mut lex_ranked: Vec<(u64, f32)> = lex.scores.into_iter().collect();
    lex_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    lex_ranked.truncate(pool_cap);

    let mut fused: HashMap<u64, f32> = HashMap::with_capacity(lex_ranked.len() + pool_cap);
    for (rank, &(id, lex_raw)) in lex_ranked.iter().enumerate() {
        let idf_cov =
            (lex.matched_idf.get(&id).copied().unwrap_or(0.0) / lex.query_total_idf).clamp(0.0, 1.0);
        let lex_conf = (lex_raw / (lex_raw + 3.5)).clamp(0.0, 1.0) * (0.15 + 0.85 * idf_cov);
        lex_conf_map.insert(id, lex_conf);
        let rrf =
            lex_conf * cfg.recall_lexical_weight * 100.0 / (cfg.recall_rrf_k + rank as f32 + 1.0);
        let exact_bonus = 0.08 * lex_conf * lex_raw.min(24.0);
        *fused.entry(id).or_insert(0.0) += rrf + exact_bonus;
    }

    let total_qw: f32 = sem_lists.iter().map(|(w, _)| *w).sum::<f32>().max(1.0);
    for (q_weight, sem_ranked) in sem_lists {
        let norm_w = (*q_weight / total_qw) * (sem_lists.len() as f32).sqrt().min(1.6);
        for (rank, &(id, cos)) in sem_ranked.iter().enumerate() {
            let rrf = cfg.recall_semantic_weight * 100.0 / (cfg.recall_rrf_k + rank as f32 + 1.0);
            let cos_margin = (cos - cfg.recall_min_semantic_cosine).max(0.0);
            *fused.entry(id).or_insert(0.0) += norm_w * (rrf + 4.0 * cos_margin);
        }
    }

    if !centered_lists.is_empty() {
        let raw_peak = sem_lists
            .first()
            .and_then(|(_, list)| list.first().map(|&(_, c)| c))
            .unwrap_or(0.5);
        let hub_weight = (1.15 - 3.2 * (raw_peak - 0.42).max(0.0)).clamp(0.35, 1.15);
        let total_cw: f32 = centered_lists.iter().map(|(w, _)| *w).sum::<f32>().max(1.0);
        for (q_weight, ctr_ranked) in centered_lists {
            let norm_w =
                hub_weight * (*q_weight / total_cw) * (centered_lists.len() as f32).sqrt().min(1.6);
            for (rank, &(id, ctr_cos)) in ctr_ranked.iter().enumerate() {
                let rrf =
                    cfg.recall_semantic_weight * 100.0 / (cfg.recall_rrf_k + rank as f32 + 1.0);
                let ctr_margin = (ctr_cos - 0.14).max(0.0);
                *fused.entry(id).or_insert(0.0) += norm_w * (rrf + 4.0 * ctr_margin);
            }
        }
    }

    FusionStageResult {
        scores: fused,
        lex_conf_map,
        matched_terms: lex.matched_terms,
        hybrid_active: true,
    }
}

/// Stage 2 + 2B: Multi-hop supersede/entity expansion and adjacent-excerpt continuity.
fn expand_stage2_graph(
    store: &OrbitalStore,
    scores: &mut HashMap<u64, f32>,
    window_floor: u64,
    hybrid_active: bool,
    asks_history: bool,
    cfg: &NarmerConfig,
) {
    let mut frontier: Vec<(u64, f32)> = scores.iter().map(|(&id, &s)| (id, s)).collect();
    frontier.sort_by(|a, b| b.1.total_cmp(&a.1));
    frontier.truncate(cfg.recall_max_records.max(8) * 2);

    let mut visited: HashSet<u64> = frontier.iter().map(|&(id, _)| id).collect();
    let mut active_nbrs = Vec::with_capacity(16);
    let mut retired_nbrs = Vec::with_capacity(16);
    let ent_scale = if hybrid_active { 0.35 } else { 0.55 };

    for hop in 1..=cfg.recall_max_hops {
        let decay = 0.68_f32.powi(hop as i32);
        let mut next_frontier = Vec::new();
        for &(seed_id, seed_score) in &frontier {
            let Some(meta) = store.meta(seed_id) else {
                continue;
            };

            for linked_opt in [meta.supersedes, meta.superseded_by] {
                if let Some(linked_id) = linked_opt
                    && let Some(lm) = store.meta(linked_id)
                    && is_recall_eligible(lm, window_floor)
                {
                    let boost = seed_score * 0.85 * decay;
                    let entry = scores.entry(linked_id).or_insert(0.0);
                    *entry = entry.max(boost);
                    if visited.insert(linked_id) {
                        next_frontier.push((linked_id, boost));
                    }
                }
            }

            for ent in &meta.entities {
                if let Some(neighbors) = store.entity_records(ent) {
                    let fanout_scale = 1.0 / (1.0 + (neighbors.len() as f32).ln());
                    active_nbrs.clear();
                    retired_nbrs.clear();
                    for &nbr_id in neighbors.iter().rev() {
                        if nbr_id == seed_id {
                            continue;
                        }
                        let Some(nm) = store.meta(nbr_id) else {
                            continue;
                        };
                        if !is_recall_eligible(nm, window_floor) {
                            continue;
                        }
                        if nm.superseded_by.is_some() {
                            if retired_nbrs.len() < 16 {
                                retired_nbrs.push(nbr_id);
                            }
                        } else {
                            active_nbrs.push(nbr_id);
                            if active_nbrs.len() >= 16 && !asks_history {
                                break;
                            }
                        }
                    }
                    let boost = seed_score * ent_scale * decay * fanout_scale;
                    let (primary, secondary) = if asks_history {
                        (&retired_nbrs, &active_nbrs)
                    } else {
                        (&active_nbrs, &retired_nbrs)
                    };
                    for &nbr_id in primary.iter().chain(secondary.iter()).take(16) {
                        let entry = scores.entry(nbr_id).or_insert(0.0);
                        *entry = entry.max(boost);
                        if visited.insert(nbr_id) {
                            next_frontier.push((nbr_id, boost));
                        }
                    }
                }
            }
        }
        next_frontier.sort_by(|a, b| b.1.total_cmp(&a.1));
        next_frontier.truncate(cfg.recall_max_records.max(8) * 2);
        frontier = next_frontier;
        if frontier.is_empty() {
            break;
        }
    }

    // Stage 2B: Gentle adjacent-excerpt continuity boost for top-2 primary hits.
    let mut top_seeds: Vec<(u64, f32)> = scores.iter().map(|(&id, &s)| (id, s)).collect();
    top_seeds.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for &(seed_id, seed_score) in top_seeds.iter().take(2) {
        let Some(seed_meta) = store.meta(seed_id) else {
            continue;
        };
        let seed_day = seed_meta.timestamp_day;
        let seed_turn = seed_meta.turn_id;
        for nbr_id in [seed_id.saturating_sub(1), seed_id.saturating_add(1)] {
            if nbr_id == seed_id {
                continue;
            }
            if let Some(nm) = store.meta(nbr_id)
                && is_recall_eligible(nm, window_floor)
                && (nm.timestamp_day - seed_day).abs() == 1
                && nm.turn_id == seed_turn
            {
                let boost = seed_score * 0.25;
                let entry = scores.entry(nbr_id).or_insert(0.0);
                *entry = entry.max(boost);
            }
        }
    }
}

/// Stage 4: Rerank faulted candidates with coverage, bigrams, supersede state, recency, and key sig.
#[allow(clippy::too_many_arguments)]
fn rerank_stage4(
    store: &OrbitalStore,
    candidates: Vec<(u64, f32)>,
    query_words: &[String],
    matched_terms: &HashMap<u64, usize>,
    lex_conf_map: &HashMap<u64, f32>,
    query_key_sig: Option<&[f32]>,
    current_turn: u64,
    hybrid_active: bool,
    asks_history: bool,
    asks_aggregation: bool,
) -> Vec<RehydrateJob> {
    let query_bigrams: HashSet<(&str, &str)> = query_words
        .windows(2)
        .filter(|w| w[0] != w[1])
        .map(|w| (w[0].as_str(), w[1].as_str()))
        .collect();

    let mut ranked: Vec<RehydrateJob> = Vec::with_capacity(candidates.len());
    for (id, base_score) in candidates {
        let Some(rec) = store.get_loaded(id) else {
            continue;
        };
        let mut final_score = base_score;

        let coverage = matched_terms.get(&id).copied().unwrap_or(0) as f32;
        let lex_conf = lex_conf_map.get(&id).copied().unwrap_or(0.0);
        if hybrid_active {
            final_score += 0.12 * lex_conf * coverage;
        } else {
            final_score += 0.35 * coverage;
        }

        if !query_bigrams.is_empty() && coverage >= 2.0 {
            let doc_words = extract_content_words(&rec.payload.statement);
            let mut matched_bigrams = HashSet::new();
            for pair in doc_words.windows(2) {
                let key = (pair[0].as_str(), pair[1].as_str());
                if query_bigrams.contains(&key) {
                    matched_bigrams.insert(key);
                }
            }
            let bg = (matched_bigrams.len() as f32).min(6.0);
            if bg > 0.0 {
                final_score += if hybrid_active {
                    0.35 * lex_conf * bg
                } else {
                    0.60 * bg
                };
            }
        }

        let is_retired = rec.meta.superseded_by.is_some();
        if is_retired {
            final_score *= if asks_history { 1.15 } else { 0.72 };
        } else if rec.meta.supersedes.is_some() && !asks_history {
            final_score *= 1.25;
        }

        let turn_frac = if current_turn > 0 {
            (rec.meta.turn_id as f32 / current_turn as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        final_score += if hybrid_active { 0.08 } else { 0.15 } * turn_frac;

        if let Some(q_sig) = query_key_sig
            && !rec.payload.key_sig.is_empty()
            && rec.payload.key_sig.len() == q_sig.len()
        {
            let sim = dot_slice(q_sig, &rec.payload.key_sig).clamp(-1.0, 1.0);
            final_score += 1.5 * sim.max(0.0);
        }

        if asks_aggregation && rec.meta.is_summary {
            final_score += if hybrid_active { 6.0 } else { 8.0 };
        }

        if rec.meta.role == RecordRole::User {
            final_score += 0.02;
        }

        ranked.push(RehydrateJob {
            record_id: id,
            prev_span: rec.payload.prev_span.clone(),
            statement: rec.payload.statement.clone(),
            true_pos: rec.meta.true_pos,
            timestamp_day: rec.meta.timestamp_day,
            role: rec.meta.role,
            score: final_score,
            is_retired,
        });
    }

    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.true_pos.cmp(&a.true_pos))
    });
    ranked
}

#[allow(clippy::too_many_arguments)]
fn select_candidates_inner(
    store: &mut OrbitalStore,
    query_text: &str,
    query_key_sig: Option<&[f32]>,
    query_embeddings: &[(&[f32], f32)],
    true_len: u64,
    live_recent_span: u64,
    current_turn: u64,
    cfg: &NarmerConfig,
    candidate_limit: usize,
    scorer: Option<&mut dyn DenseScorer>,
    context_terms: &[String],
) -> io::Result<(Vec<RehydrateJob>, bool)> {
    if store.is_empty() || is_followup_only(query_text) {
        return Ok((Vec::new(), false));
    }

    let query_words = extract_content_words(query_text);
    let q_embs_norm: Vec<(Vec<f32>, f32)> = if store.has_embeddings() {
        query_embeddings
            .iter()
            .filter(|(_, w)| w.is_finite() && *w > 0.0)
            .filter_map(|(v, w)| normalize_l2_vec(v).map(|nv| (nv, *w)))
            .collect()
    } else {
        Vec::new()
    };
    if query_words.is_empty() && context_terms.is_empty() && q_embs_norm.is_empty() {
        return Ok((Vec::new(), false));
    }

    let lower_q = query_text.to_ascii_lowercase();
    let asks_history = lower_q.contains("originally")
        || lower_q.contains("previous")
        || lower_q.contains("before")
        || lower_q.contains("first ")
        || lower_q.contains("old ")
        || lower_q.contains("last year")
        || lower_q.contains("used to");
    let asks_aggregation = lower_q.contains("most frequent")
        || lower_q.contains("most ")
        || lower_q.contains("least ")
        || lower_q.contains("highest")
        || lower_q.contains("lowest")
        || lower_q.contains("average")
        || lower_q.contains("mean ")
        || lower_q.contains("total")
        || lower_q.contains("how many")
        || lower_q.contains("overall")
        || lower_q.contains("breakdown")
        || lower_q.contains("distribution")
        || lower_q.contains("summary");

    let window_floor = true_len.saturating_sub(live_recent_span);
    let pool_cap = (cfg.recall_max_records * 12).max(192);

    let lex = score_stage1a_lexical(
        store,
        &query_words,
        context_terms,
        window_floor,
        asks_aggregation,
    );
    let (sem_lists, centered_lists) =
        score_stage1b_dense(store, &q_embs_norm, window_floor, pool_cap, cfg, scorer);
    let FusionStageResult {
        mut scores,
        lex_conf_map,
        matched_terms,
        hybrid_active,
    } = fuse_stage1c_rrf(lex, &sem_lists, &centered_lists, pool_cap, cfg);

    if scores.is_empty() {
        return Ok((Vec::new(), hybrid_active));
    }

    expand_stage2_graph(
        store,
        &mut scores,
        window_floor,
        hybrid_active,
        asks_history,
        cfg,
    );

    // Stage 3: Fault candidate payloads in from disk before final reranking (§3.3).
    let mut candidates: Vec<(u64, f32)> = scores.into_iter().collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    candidates.truncate(candidate_limit);
    for &(id, _) in &candidates {
        store.ensure_loaded(id, current_turn)?;
    }

    let ranked = rerank_stage4(
        store,
        candidates,
        &query_words,
        &matched_terms,
        &lex_conf_map,
        query_key_sig,
        current_turn,
        hybrid_active,
        asks_history,
        asks_aggregation,
    );
    Ok((ranked, hybrid_active))
}

/// Fuses external cross-encoder reranker logits (`rerank_logits[i]` aligned with `candidates[i]`)
/// into each candidate's `score`, preserving high-confidence Stage-4 summary/exact-match priors
/// while letting the cross-encoder dominate fine-grained semantic/reasoning relevance.
pub fn fuse_rerank_scores(
    store: &OrbitalStore,
    candidates: &mut [RehydrateJob],
    rerank_logits: &[f32],
) {
    if candidates.is_empty() || rerank_logits.len() != candidates.len() {
        return;
    }
    let stage4_max = candidates.iter().map(|j| j.score).fold(1e-6_f32, f32::max);

    // Rank candidates by cross-encoder logit descending for clean RRF stability.
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| rerank_logits[b].total_cmp(&rerank_logits[a]));
    let mut ce_rank = vec![candidates.len(); candidates.len()];
    for (r, &idx) in order.iter().enumerate() {
        ce_rank[idx] = r;
    }

    for (idx, job) in candidates.iter_mut().enumerate() {
        let logit = rerank_logits[idx];
        let prob = if logit.is_finite() {
            1.0 / (1.0 + (-logit.clamp(-20.0, 20.0)).exp())
        } else {
            0.0
        };
        let rrf = 100.0 / (16.0 + ce_rank[idx] as f32 + 1.0);
        let stage4_norm = (job.score / stage4_max).clamp(0.0, 1.0);
        // Preserve structured/frequency summary records prominently when already surfaced.
        let summary_bonus = if store.meta(job.record_id).is_some_and(|m| m.is_summary) {
            2.5
        } else {
            0.0
        };
        job.score = 0.70 * (rrf + 4.0 * prob) + 0.30 * (6.0 * stage4_norm) + summary_bonus;
    }
}

/// Stage 5: Packs ranked candidates up to `recall_max_records` and `recalled_cap` estimated
/// tokens (applying Maximal Marginal Relevance when embeddings are resident and
/// `recall_mmr_lambda < 1.0`), then returns the selected blocks sorted chronologically.
pub fn pack_reranked_jobs(
    store: &OrbitalStore,
    mut ranked: Vec<RehydrateJob>,
    hybrid_active: bool,
    cfg: &NarmerConfig,
) -> Vec<RehydrateJob> {
    if ranked.is_empty() {
        return Vec::new();
    }
    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.true_pos.cmp(&a.true_pos))
    });

    // Use max(char/3, word*4/3) + chat-wrapper overhead so dense code/JSON/table chunks
    // never underestimate BPE length and get truncated downstream after chronological sorting.
    let job_est_tokens = |stmt: &str| -> usize {
        let char_toks = stmt.len().div_ceil(3);
        let word_toks = stmt.split_whitespace().count() * 4 / 3;
        char_toks.max(word_toks).saturating_add(16)
    };

    let use_mmr = hybrid_active && cfg.recall_mmr_lambda < 0.999 && ranked.len() > 1;
    let mut selected = Vec::new();
    let mut est_tokens = 0usize;

    if !use_mmr {
        for job in ranked {
            if selected.len() >= cfg.recall_max_records {
                break;
            }
            let job_tokens = job_est_tokens(&job.statement);
            if est_tokens + job_tokens > cfg.recalled_cap && !selected.is_empty() {
                break;
            }
            est_tokens += job_tokens;
            selected.push(job);
        }
    } else {
        let top_score = ranked[0].score.max(1e-6);
        let lambda = cfg.recall_mmr_lambda.clamp(0.05, 1.0);
        let centroid = store.embedding_centroid_unit();
        let mmr_beta = 0.90_f32;
        let mut used = vec![false; ranked.len()];
        let mut selected_embs: Vec<(u64, &[f32], f32, f32)> =
            Vec::with_capacity(cfg.recall_max_records);

        let emb_stats = |emb: &[f32]| -> (f32, f32) {
            if let Some(ref c) = centroid
                && c.len() == emb.len()
            {
                let h = dot_slice(emb, c).clamp(-1.0, 1.0);
                let denom = (1.0 - mmr_beta * h * h).max(1e-4).sqrt();
                (h, denom)
            } else {
                (0.0, 1.0)
            }
        };

        // Always lock in Rank #1 first.
        let first_toks = job_est_tokens(&ranked[0].statement);
        used[0] = true;
        est_tokens += first_toks;
        if let Some(emb) = store.embedding(ranked[0].record_id) {
            let (h, d) = emb_stats(emb);
            selected_embs.push((ranked[0].record_id, emb, h, d));
        }
        selected.push(ranked[0].clone());

        while selected.len() < cfg.recall_max_records {
            let mut best_idx: Option<usize> = None;
            let mut best_mmr = f32::NEG_INFINITY;
            for (idx, job) in ranked.iter().enumerate() {
                if used[idx] {
                    continue;
                }
                let rel = (job.score / top_score).clamp(0.0, 1.0);
                let max_sim = if let Some(cand_emb) = store.embedding(job.record_id) {
                    let (hc, dc) = emb_stats(cand_emb);
                    let use_ctr = centroid.as_ref().is_some_and(|c| c.len() == cand_emb.len());
                    selected_embs
                        .iter()
                        .filter(|(_, se, _, _)| se.len() == cand_emb.len())
                        .map(|&(sid, se, hs, ds)| {
                            let raw = dot_slice(cand_emb, se).clamp(0.0, 1.0);
                            let mut sim = if use_ctr {
                                ((raw - mmr_beta * hc * hs) / (dc * ds)).clamp(0.0, 1.0)
                            } else {
                                raw
                            };
                            // Mildly relax penalty for genuine adjacent continuation chunks (not near-dups).
                            if raw < 0.94 && job.record_id.abs_diff(sid) == 1 {
                                sim *= 0.55;
                            }
                            sim
                        })
                        .fold(0.0_f32, f32::max)
                } else {
                    0.0
                };
                let mmr = lambda * rel - (1.0 - lambda) * max_sim;
                if mmr > best_mmr {
                    best_mmr = mmr;
                    best_idx = Some(idx);
                }
            }
            let Some(pick) = best_idx else {
                break;
            };
            // Stop cleanly once the next highest-MMR candidate exceeds the remaining budget,
            // rather than scanning down the tail for an artificially short outlier chunk.
            let pick_tokens = job_est_tokens(&ranked[pick].statement);
            if est_tokens + pick_tokens > cfg.recalled_cap {
                break;
            }
            // On large recall budgets, stop adding low-marginal-utility tail distractors once
            // at least 6 passages and 1,536 tokens are packed; short budgets (e.g. NoLiMa) are untouched.
            if cfg.recall_mmr_min_gain > 0.0
                && cfg.recalled_cap >= 2048
                && selected.len() >= 6
                && est_tokens >= 1536
                && best_mmr < cfg.recall_mmr_min_gain
            {
                break;
            }
            used[pick] = true;
            est_tokens += pick_tokens;
            if let Some(emb) = store.embedding(ranked[pick].record_id) {
                let (h, d) = emb_stats(emb);
                selected_embs.push((ranked[pick].record_id, emb, h, d));
            }
            selected.push(ranked[pick].clone());
        }
    }

    // Present recalled blocks in chronological true_pos order so superseded -> current reads naturally.
    selected.sort_by_key(|j| j.true_pos);
    selected
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orbital::RecordPayload;

    #[test]
    fn hybrid_recall_finds_zero_keyword_overlap_semantic_needle() {
        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        let cfg = NarmerConfig {
            recall_max_records: 4,
            recalled_cap: 256,
            ..NarmerConfig::default()
        };

        // Insert unrelated lexical distractor with orthogonal vector.
        store.insert_with_embedding(
            RecordPayload {
                statement: "The merchant ate breakfast before the stagecoach departed.".into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words("The merchant ate breakfast before the stagecoach departed."),
            Vec::new(),
            None,
            100,
            1,
            1,
            false,
            Some(&[1.0, 0.0, 0.0, 0.0]),
        );

        // Insert zero-keyword-overlap needle ("Calvinia" <-> "South Africa") with aligned vector.
        store.insert_with_embedding(
            RecordPayload {
                statement: "There was an engineer living in Calvinia, named Mandy.".into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words("There was an engineer living in Calvinia, named Mandy."),
            vec!["calvinia".into(), "mandy".into()],
            None,
            200,
            2,
            2,
            false,
            Some(&[0.0, 0.98, 0.2, 0.0]),
        );

        // Pure lexical recall misses completely.
        let lex_only = select_for_recall(
            &mut store,
            "Which character has been to South Africa?",
            None,
            4000,
            512,
            10,
            &cfg,
        )
        .unwrap();
        assert!(lex_only.is_empty());

        // Hybrid recall with aligned query embedding finds the needle cleanly.
        let hybrid = select_for_recall_hybrid(
            &mut store,
            "Which character has been to South Africa?",
            None,
            Some(&[0.0, 1.0, 0.0, 0.0]),
            4000,
            512,
            10,
            &cfg,
        )
        .unwrap();
        assert_eq!(hybrid.len(), 1);
        assert!(hybrid[0].statement.contains("Calvinia"));
        assert!(hybrid[0].statement.contains("Mandy"));
    }

    #[test]
    fn hybrid_recall_preserves_exact_bm25_and_ignores_dim_mismatch() {
        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        let cfg = NarmerConfig {
            recall_max_records: 2,
            recalled_cap: 256,
            ..NarmerConfig::default()
        };

        store.insert_with_embedding(
            RecordPayload {
                statement: "North dock gate code is COBALT-3928.".into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words("North dock gate code is COBALT-3928."),
            vec!["cobalt-3928".into()],
            None,
            100,
            1,
            1,
            false,
            Some(&[0.8, 0.6]),
        );

        // Wrong query dim (3 vs 2) must not panic and still returns lexical hit.
        let hits = select_for_recall_hybrid(
            &mut store,
            "What is the north dock gate code?",
            None,
            Some(&[1.0, 0.0, 0.0]),
            4000,
            512,
            10,
            &cfg,
        )
        .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].statement.contains("COBALT-3928"));
    }

    #[test]
    fn recurring_entity_cluster_cannot_outrank_rank1_semantic_needle() {
        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        let cfg = NarmerConfig {
            recall_max_records: 3,
            recalled_cap: 512,
            ..NarmerConfig::default()
        };

        // 12 recurring novel excerpts sharing "Lexy" & "Captain" with moderate semantic score.
        for i in 0..12u64 {
            let stmt = format!("Lexy spoke with Captain Grey near harbor berth {i}.");
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt.clone(),
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &extract_content_words(&stmt),
                vec!["lexy".into(), "captain".into(), "grey".into()],
                None,
                100 + i * 20,
                1 + i,
                1 + i as i32,
                false,
                Some(&[0.35, 0.93, 0.0, 0.0]),
            );
        }

        // One unique zero-keyword-overlap needle with Rank #1 semantic score & 0 neighbors.
        store.insert_with_embedding(
            RecordPayload {
                statement: "Actually, Yuki lives next to the Kiasma museum.".into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words("Actually, Yuki lives next to the Kiasma museum."),
            vec!["yuki".into(), "kiasma".into()],
            None,
            600,
            20,
            20,
            false,
            Some(&[0.98, 0.20, 0.0, 0.0]),
        );

        let hits = select_for_recall_hybrid(
            &mut store,
            "Which character has been to Helsinki?",
            None,
            Some(&[1.0, 0.0, 0.0, 0.0]),
            4000,
            512,
            30,
            &cfg,
        )
        .unwrap();
        assert!(
            hits.iter()
                .any(|j| j.statement.contains("Kiasma") && j.statement.contains("Yuki")),
            "unique Rank-#1 semantic needle was displaced by recurring entity cluster: {hits:?}"
        );
    }

    #[test]
    fn multi_query_rrf_retrieves_distinct_choice_evidence_and_adjacent_context() {
        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        let cfg = NarmerConfig {
            recall_max_records: 4,
            recalled_cap: 512,
            ..NarmerConfig::default()
        };

        // Two orthogonal evidence passages + one adjacent continuation passage (same turn_id, day+1).
        store.insert_with_embedding(
            RecordPayload {
                statement: "Module Alpha computes tax rate as 7.5%.".into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words("Module Alpha computes tax rate as 7.5%."),
            Vec::new(),
            None,
            100,
            1,
            1,
            false,
            Some(&[1.0, 0.0, 0.0, 0.0]),
        );
        store.insert_with_embedding(
            RecordPayload {
                statement: "Module Alpha continuation: exempts educational books.".into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words("Module Alpha continuation: exempts educational books."),
            Vec::new(),
            None,
            200,
            1,
            2,
            false,
            Some(&[0.0, 0.0, 1.0, 0.0]),
        );
        store.insert_with_embedding(
            RecordPayload {
                statement: "Module Beta caps shipping weight at 20 kg.".into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words("Module Beta caps shipping weight at 20 kg."),
            Vec::new(),
            None,
            600,
            1,
            10,
            false,
            Some(&[0.0, 1.0, 0.0, 0.0]),
        );

        let q_main = [1.0_f32, 0.0, 0.0, 0.0];
        let q_choice = [0.0_f32, 1.0, 0.0, 0.0];
        let hits = select_for_recall_multi_query(
            &mut store,
            "Which statement is correct?",
            None,
            &[(&q_main, 1.0), (&q_choice, 0.5)],
            4000,
            512,
            5,
            &cfg,
        )
        .unwrap();
        assert!(hits.iter().any(|h| h.statement.contains("7.5%")));
        assert!(hits.iter().any(|h| h.statement.contains("20 kg")));
        assert!(
            hits.iter()
                .any(|h| h.statement.contains("exempts educational books"))
        );
    }

    #[test]
    fn code_and_json_budget_uses_char_aware_token_estimate() {
        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        let cfg = NarmerConfig {
            recall_max_records: 8,
            recalled_cap: 200,
            ..NarmerConfig::default()
        };
        // Dense zero-whitespace JSON chunk: 450 chars (~150 BPE tokens, only 1 whitespace word!).
        let dense_json = format!("{{\"key\":\"alpha\",\"payload\":\"{}\"}}", "x".repeat(420));
        for i in 0..4u64 {
            store.insert_with_embedding(
                RecordPayload {
                    statement: format!("{dense_json}{i}"),
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &extract_content_words("alpha payload"),
                Vec::new(),
                None,
                100 + i * 200,
                1,
                1 + i as i32,
                false,
                Some(&[1.0, 0.0, 0.0, 0.0]),
            );
        }
        let hits = select_for_recall_hybrid(
            &mut store,
            "alpha payload",
            None,
            Some(&[1.0, 0.0, 0.0, 0.0]),
            4000,
            512,
            5,
            &cfg,
        )
        .unwrap();
        // With char-aware budgeting (~172 est tokens each), only 1 fits inside recalled_cap=200.
        assert_eq!(hits.len(), 1);
    }

    #[test]
    fn okapi_bm25_prefers_concise_fact_over_verbose_boilerplate() {
        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        let cfg = NarmerConfig {
            recall_max_records: 1,
            recalled_cap: 512,
            ..NarmerConfig::default()
        };

        let verbose = format!(
            "Meeting notes about turbine calibration. {} General facility background.",
            "routine inspection log entry ".repeat(60)
        );
        store.insert(
            RecordPayload {
                statement: verbose.clone(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words(&verbose),
            Vec::new(),
            None,
            100,
            1,
            1,
            false,
        );

        let concise = "Turbine calibration limit is 4200 RPM.";
        store.insert(
            RecordPayload {
                statement: concise.into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words(concise),
            Vec::new(),
            None,
            200,
            1,
            2,
            false,
        );

        let hits =
            select_for_recall(&mut store, "turbine calibration", None, 4000, 512, 5, &cfg).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].statement.contains("4200 RPM"));
    }

    #[test]
    fn mmr_diversity_replaces_near_duplicate_with_distinct_evidence() {
        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        let cfg = NarmerConfig {
            recall_max_records: 2,
            recalled_cap: 512,
            recall_mmr_lambda: 0.70,
            ..NarmerConfig::default()
        };

        // Two near-identical chunks along [0.80, 0.0, 0.60, 0.0] and one distinct chunk along
        // [0.0, 0.80, 0.60, 0.0] (low inter-chunk similarity 0.36 vs duplicate similarity ~1.0).
        store.insert_with_embedding(
            RecordPayload {
                statement: "Primary evidence A: rate limit is 100 req/s.".into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words("Primary evidence A: rate limit is 100 req/s."),
            Vec::new(),
            None,
            100,
            1,
            1,
            false,
            Some(&[0.80, 0.0, 0.60, 0.0]),
        );
        store.insert_with_embedding(
            RecordPayload {
                statement: "Overlapping duplicate A2: rate limit is 100 req/s.".into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words("Overlapping duplicate A2: rate limit is 100 req/s."),
            Vec::new(),
            None,
            150,
            1,
            2,
            false,
            Some(&[0.79, 0.0, 0.61, 0.0]),
        );
        store.insert_with_embedding(
            RecordPayload {
                statement: "Distinct evidence B: burst window resets every 60s.".into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words("Distinct evidence B: burst window resets every 60s."),
            Vec::new(),
            None,
            500,
            1,
            10,
            false,
            Some(&[0.0, 0.80, 0.60, 0.0]),
        );

        // Without MMR (lambda=1.0), both near-duplicate "rate limit" chunks fill the 2 slots.
        let no_mmr_cfg = NarmerConfig {
            recall_mmr_lambda: 1.0,
            ..cfg.clone()
        };
        let dup_hits = select_for_recall_hybrid(
            &mut store,
            "rate limit policy",
            None,
            Some(&[0.65, 0.55, 0.52, 0.0]),
            4000,
            512,
            5,
            &no_mmr_cfg,
        )
        .unwrap();
        assert_eq!(dup_hits.len(), 2);
        assert!(dup_hits.iter().all(|h| h.statement.contains("rate limit")));

        // With MMR (lambda=0.70), the second near-duplicate yields its slot to Distinct evidence B.
        let hits = select_for_recall_hybrid(
            &mut store,
            "rate limit policy",
            None,
            Some(&[0.65, 0.55, 0.52, 0.0]),
            4000,
            512,
            5,
            &cfg,
        )
        .unwrap();
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().any(|h| h.statement.contains("rate limit")));
        assert!(
            hits.iter()
                .any(|h| h.statement.contains("Distinct evidence B"))
        );
    }

    #[test]
    fn document_centroid_hubness_removal_surfaces_buried_needle() {
        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        let cfg = NarmerConfig {
            recall_max_records: 3,
            recalled_cap: 512,
            ..NarmerConfig::default()
        };

        // 24 generic background prose chunks tightly clustered around the corpus mean [1, 0, 0, 0].
        for i in 0..24u64 {
            let s = format!("Generic story paragraph #{i} describing the afternoon weather.");
            store.insert_with_embedding(
                RecordPayload {
                    statement: s.clone(),
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &extract_content_words(&s),
                Vec::new(),
                None,
                100 + i * 20,
                1,
                1 + i as i32,
                false,
                Some(&[0.99, 0.05, 0.05, 0.0]),
            );
        }

        // Buried zero-keyword-overlap needle orthogonal to the prose hub on dim 1.
        let needle = "Mandy works near the Kiasma art museum.";
        store.insert_with_embedding(
            RecordPayload {
                statement: needle.into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words(needle),
            vec!["mandy".into(), "kiasma".into()],
            None,
            900,
            1,
            30,
            false,
            Some(&[0.10, 0.99, 0.0, 0.0]),
        );

        // Query has moderate projection on prose hub (0.45) and modest projection on needle dim (0.35),
        // so raw cosine slightly favors hubs (0.46 > 0.39) while centered cosine strongly favors the needle.
        let hits = select_for_recall_hybrid(
            &mut store,
            "Which person visited Helsinki?",
            None,
            Some(&[0.45, 0.35, 0.0, 0.82]),
            4000,
            512,
            5,
            &cfg,
        )
        .unwrap();
        assert!(
            hits.iter().any(|h| h.statement.contains("Kiasma")),
            "buried needle should surface via dual-channel centered cosine: {hits:?}"
        );
    }

    #[test]
    fn format_rehydrate_block_sorts_chronologically_with_role_and_supersede_tags() {
        let jobs = vec![
            RehydrateJob {
                record_id: 2,
                prev_span: String::new(),
                statement: "Switched deployment target to eu-west-1.".into(),
                true_pos: 500,
                timestamp_day: 4,
                role: RecordRole::Assistant,
                score: 10.0,
                is_retired: false,
            },
            RehydrateJob {
                record_id: 1,
                prev_span: "Region setup:".into(),
                statement: "Deployment target is us-east-1.".into(),
                true_pos: 100,
                timestamp_day: 1,
                role: RecordRole::User,
                score: 5.0,
                is_retired: true,
            },
        ];
        let block = format_rehydrate_block(&jobs);
        let lines: Vec<&str> = block.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(
            lines[0],
            "[Day 1 | User | SUPERSEDED] Region setup: Deployment target is us-east-1."
        );
        assert_eq!(
            lines[1],
            "[Day 4 | Assistant] Switched deployment target to eu-west-1."
        );
    }

    #[test]
    fn budget_gated_mmr_min_gain_prunes_large_tail_without_touching_short_budgets() {
        let mut store = OrbitalStore::new(4 * 1024 * 1024, 16 * 1024 * 1024, None).unwrap();
        let mut jobs = Vec::new();
        let long_body = "evidence ".repeat(90); // ~270 est tokens per chunk
        for i in 0..10u64 {
            let mut emb = vec![0.0_f32; 10];
            emb[i as usize] = 1.0;
            let stmt = format!("chunk {i} {long_body}");
            let id = store.insert_with_embedding(
                RecordPayload {
                    statement: stmt.clone(),
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &[format!("tok{i}")],
                Vec::new(),
                None,
                i * 400,
                1,
                i as i32,
                false,
                Some(&emb),
            );
            jobs.push(RehydrateJob {
                record_id: id,
                prev_span: String::new(),
                statement: stmt,
                true_pos: i * 400,
                timestamp_day: i as i32,
                role: RecordRole::User,
                // First 6 are strong (10.0..8.5); tail 4 have low marginal relevance (2.0 => rel=0.2, mmr=0.156 < 0.40).
                score: if i < 6 { 10.0 - 0.3 * i as f32 } else { 2.0 },
                is_retired: false,
            });
        }

        // Large recalled budget (`>= 2048`): stops after 6 strong passages (~1,700 tokens) instead of packing tail noise.
        let large_cfg = NarmerConfig {
            recalled_cap: 3584,
            recall_max_records: 10,
            recall_mmr_lambda: 0.78,
            recall_mmr_min_gain: 0.40,
            ..NarmerConfig::default()
        };
        let large_picked = pack_reranked_jobs(&store, jobs.clone(), true, &large_cfg);
        assert_eq!(large_picked.len(), 6);

        // Short budget (`recalled_cap = 1280`, short 1-sentence chunks): never triggers early-stop.
        let short_jobs: Vec<RehydrateJob> = jobs
            .into_iter()
            .map(|mut j| {
                j.statement = format!("short fact {}", j.record_id);
                j
            })
            .collect();
        let short_cfg = NarmerConfig {
            recalled_cap: 1280,
            recall_max_records: 10,
            recall_mmr_lambda: 0.78,
            recall_mmr_min_gain: 0.40,
            ..NarmerConfig::default()
        };
        let short_picked = pack_reranked_jobs(&store, short_jobs, true, &short_cfg);
        assert_eq!(short_picked.len(), 10);
    }

    #[test]
    fn pack_reranked_jobs_stops_without_length_bias() {
        let mut store = OrbitalStore::new(1024 * 1024, 0, None).unwrap();
        let body = "word ".repeat(60); // ~300 chars -> ~116 est tokens
        let mut jobs = Vec::new();
        for i in 0..4u64 {
            let mut emb = vec![0.0_f32; 4];
            emb[i as usize] = 1.0;
            // Rank #3 (last) is tiny (~20 tokens) and much lower scored than rank #2 (~116 tokens).
            let stmt = if i == 3 {
                "tiny tail outlier".to_string()
            } else {
                format!("chunk {i} {body}")
            };
            let id = store.insert_with_embedding(
                RecordPayload {
                    statement: stmt.clone(),
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &[format!("k{i}")],
                Vec::new(),
                None,
                i * 100,
                1,
                i as i32,
                false,
                Some(&emb),
            );
            jobs.push(RehydrateJob {
                record_id: id,
                prev_span: String::new(),
                statement: stmt,
                true_pos: i * 100,
                timestamp_day: i as i32,
                role: RecordRole::User,
                score: 10.0 - 2.0 * i as f32,
                is_retired: false,
            });
        }

        // Budget fits 2 normal chunks (~232 tokens) with ~48 tokens leftover — enough for the
        // tiny rank-#3 outlier, which must NOT jump ahead of the higher-ranked rank-#2 chunk.
        let cfg = NarmerConfig {
            recalled_cap: 280,
            recall_max_records: 4,
            recall_mmr_lambda: 0.78,
            recall_mmr_min_gain: 0.0,
            ..NarmerConfig::default()
        };
        let picked_mmr = pack_reranked_jobs(&store, jobs.clone(), true, &cfg);
        assert_eq!(picked_mmr.len(), 2);
        assert!(picked_mmr.iter().all(|j| j.statement != "tiny tail outlier"));

        let picked_plain = pack_reranked_jobs(&store, jobs, false, &cfg);
        assert_eq!(picked_plain.len(), 2);
        assert!(picked_plain.iter().all(|j| j.statement != "tiny tail outlier"));
    }
}
