//! Orbital recall selection: IDF/BM25 rarity, multi-hop entity & variable-chain expansion,
//! update/history awareness, and optional model-native key-signature reranking (§3.4).

use std::collections::{HashMap, HashSet};
use std::io;

use crate::codebook::dot_slice;
use crate::config::NarmerConfig;
use crate::orbital::gate::{extract_content_words, for_each_content_word, is_followup_only};
use crate::orbital::store::{
    OrbitalStore, RecordMeta, RecordRole, normalize_l2_vec, score_slab_batch_parallel,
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

/// Lexical and dense semantic recall confidence diagnostics for a user query.
///
/// Host engines can inspect `needs_query_expansion` before invoking orbital recall to decide
/// whether to run an optional dense-only hypothetical passage expansion (HyDE) on a scratch slot
/// when the query is both lexically under-grounded (OOV stem term) and semantically distant from
/// the corpus (`peak_dense_cos < 0.55`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RecallConfidence {
    /// Total substantive content words (`len >= 4`, non-stopword) extracted from the query stem.
    pub stem_terms: usize,
    /// Number of substantive query-stem words completely absent (`df == 0`) from eligible records.
    pub oov_stem_terms: usize,
    /// Number of rare query-stem words (`df > 0`, `df/N <= 0.08`) matched in eligible records.
    pub rare_matched_stem_terms: usize,
    /// Peak raw dense cosine similarity across eligible records (`0.0` if dense embeddings unused).
    pub peak_dense_cos: f32,
    /// True when the query has out-of-vocabulary stem term(s), fewer than two rare lexical
    /// anchors (`df/N <= 0.08`) in eligible records, and weak semantic similarity
    /// (`peak_dense_cos < 0.55` when dense embeddings are provided).
    pub needs_query_expansion: bool,
}

/// Evaluates lexical and dense recall confidence for `query_text` against `store` without
/// mutating session state. Runs in `< 0.1 ms` on CPU using the inverted index and embedding slab.
pub fn assess_recall_confidence(
    store: &OrbitalStore,
    query_text: &str,
    query_embeddings: &[(&[f32], f32)],
    window_floor: u64,
) -> RecallConfidence {
    let n_docs = store.len();
    if n_docs < 20 {
        return RecallConfidence::default();
    }
    let stem = query_text
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or(query_text);
    let mut seen: HashSet<String> = HashSet::new();
    let mut stem_terms = 0usize;
    let mut oov_stem_terms = 0usize;
    let mut rare_matched_stem_terms = 0usize;
    let n_f = n_docs as f32;

    for w in extract_content_words(stem) {
        if w.len() < 4 || !seen.insert(w.clone()) {
            continue;
        }
        stem_terms += 1;
        match store.inverted_postings(&w) {
            None => oov_stem_terms += 1,
            Some(postings) => {
                let mut elig_df = 0usize;
                for &(rec_id, _) in postings {
                    if let Some(m) = store.meta(rec_id)
                        && is_recall_eligible(m, window_floor)
                    {
                        elig_df += 1;
                    }
                }
                if elig_df == 0 {
                    oov_stem_terms += 1;
                } else if (elig_df as f32) / n_f <= 0.08 {
                    rare_matched_stem_terms += 1;
                }
            }
        }
    }

    let mut peak_dense_cos = 0.0_f32;
    let has_dense = !query_embeddings.is_empty();
    if has_dense {
        let (slab_dim, emb_slab, emb_slot, is_uniform) = store.emb_slab_info();
        if is_uniform
            && slab_dim > 0
            && let Some((q0, _)) = query_embeddings.first()
            && q0.len() == slab_dim
            && let Some(q_unit) = normalize_l2_vec(q0)
        {
            let num_slots = emb_slab.len() / slab_dim;
            let mut scores = vec![0.0_f32; num_slots];
            score_slab_batch_parallel(
                &[q_unit.as_slice()],
                emb_slab,
                slab_dim,
                num_slots,
                &mut scores,
            );
            for (rec_id, meta) in store.metas().iter().enumerate() {
                if !is_recall_eligible(meta, window_floor) {
                    continue;
                }
                let slot = emb_slot[rec_id];
                if slot != u32::MAX {
                    let s = scores[slot as usize];
                    if s > peak_dense_cos {
                        peak_dense_cos = s;
                    }
                }
            }
        }
    }

    let needs_query_expansion =
        oov_stem_terms >= 1 && rare_matched_stem_terms < 2 && (!has_dense || peak_dense_cos < 0.55);

    RecallConfidence {
        stem_terms,
        oov_stem_terms,
        rare_matched_stem_terms,
        peak_dense_cos,
        needs_query_expansion,
    }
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
    rare_code_idf: HashMap<u64, f32>,
    rare_label_postings: Vec<Vec<u64>>,
    answer_label_postings: Vec<Vec<u64>>,
    starved_entity_postings: Vec<Vec<u64>>,
    clause_idf_cov: HashMap<u64, f32>,
    clause_top_bonus: HashMap<u64, f32>,
    has_enumerated_clauses: bool,
    has_uppercase_hyphen_code: bool,
    query_total_idf: f32,
}

/// Returns `true` for opaque alphanumeric identifiers (e.g., `SKU40921`, `E02387`, `ENG-4821`,
/// `CVE-2024-1234`) that dense bi-encoders cannot generalize across semantically.
/// Excludes plain numbers, dates, single-digit tokens, and English ordinals (`19th`, `21st`).
#[inline]
fn is_opaque_code_token(word: &str) -> bool {
    let bytes = word.as_bytes();
    if bytes.len() < 4 {
        return false;
    }
    let alpha = bytes.iter().filter(|b| b.is_ascii_alphabetic()).count();
    let digits = bytes.iter().filter(|b| b.is_ascii_digit()).count();
    if alpha == 0 || digits < 2 {
        return false;
    }
    if alpha == 2 && bytes.len() == digits + 2 {
        let suf = &word[word.len() - 2..];
        if matches!(suf, "st" | "nd" | "rd" | "th") {
            return false;
        }
    }
    true
}

/// Returns `true` for raw ALL-CAPS hyphenated codes (e.g., `IE-CE`, `US-CA`, `UTF-8`,
/// `FIN-WAIT-1`) that carry exact identifier semantics lost by lowercasing and bi-encoder smoothing.
#[inline]
fn is_uppercase_hyphen_code(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    if bytes.len() < 4 || bytes.len() > 20 || !bytes.contains(&b'-') {
        return false;
    }
    let mut upper = 0usize;
    let mut seg_has_alnum = false;
    for &b in bytes {
        if b.is_ascii_lowercase() {
            return false;
        }
        if b.is_ascii_uppercase() {
            upper += 1;
            seg_has_alnum = true;
        } else if b.is_ascii_digit() {
            seg_has_alnum = true;
        } else if b == b'-' {
            if !seg_has_alnum {
                return false;
            }
            seg_has_alnum = false;
        } else {
            return false;
        }
    }
    upper >= 2 && seg_has_alnum
}

/// Returns `true` if a trimmed line begins with an explicit list/enumeration marker such as
/// `(1) `, `1. `, `1) `, `- `, `* `, or `• `.
#[inline]
fn is_enumerated_clause_line(line: &str) -> bool {
    let t = line.trim_start();
    if t.starts_with("- ") || t.starts_with("* ") || t.starts_with("• ") {
        return true;
    }
    let bytes = t.as_bytes();
    if bytes.len() >= 4
        && bytes[0] == b'('
        && bytes[1].is_ascii_digit()
        && bytes[2] == b')'
        && bytes[3].is_ascii_whitespace()
    {
        return true;
    }
    if bytes.len() >= 3
        && bytes[0].is_ascii_digit()
        && matches!(bytes[1], b'.' | b')')
        && bytes[2].is_ascii_whitespace()
    {
        return true;
    }
    false
}

/// Splits a single line containing inline parenthesized enumeration markers (`(1) ... (2) ... (3) ...`)
/// into individual clause slices when at least 3 sequential markers appear on the line.
fn split_inline_enumerated_clauses(line: &str) -> Option<Vec<&str>> {
    let bytes = line.as_bytes();
    let mut offsets: Vec<usize> = Vec::new();
    let mut expected = b'1';
    let mut i = 0usize;
    while i + 3 < bytes.len() && expected <= b'9' {
        if bytes[i] == b'('
            && bytes[i + 1] == expected
            && bytes[i + 2] == b')'
            && bytes[i + 3].is_ascii_whitespace()
            && (i == 0 || bytes[i - 1].is_ascii_whitespace() || matches!(bytes[i - 1], b':' | b';' | b',' | b'.'))
        {
            offsets.push(i);
            expected += 1;
            i += 4;
        } else {
            i += 1;
        }
    }
    if offsets.len() < 3 {
        return None;
    }
    let mut out = Vec::with_capacity(offsets.len());
    for (k, &start) in offsets.iter().enumerate() {
        let end = offsets.get(k + 1).copied().unwrap_or(line.len());
        out.push(line[start..end].trim());
    }
    Some(out)
}

/// Extracts distinctive named/proper-noun entities (ALL-CAPS acronyms like `HTTP`/`CUDA` and
/// CamelCase/MixedCase identifiers like `TensorRT`/`PyTorch`/`OpenAI`) from a raw query
/// before lowercasing, along with their query occurrence count.
fn extract_distinctive_query_entities(query_text: &str) -> HashMap<String, usize> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for raw in query_text.split_whitespace() {
        let clean = raw.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_');
        let bytes = clean.as_bytes();
        let is_all_caps = (4..=24).contains(&bytes.len())
            && bytes.iter().filter(|b| b.is_ascii_uppercase()).count() >= 4
            && !bytes.iter().any(|b| b.is_ascii_lowercase())
            && bytes
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
        let is_mixed_case = (4..=32).contains(&bytes.len())
            && bytes.iter().skip(1).any(|b| b.is_ascii_uppercase())
            && bytes.iter().any(|b| b.is_ascii_lowercase())
            && bytes
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
        if is_all_caps || is_mixed_case {
            let words = extract_content_words(clean);
            if words.len() == 1 && words[0].len() >= 4 {
                *counts.entry(words[0].clone()).or_insert(0) += 1;
            }
        }
    }
    counts
}

/// Extracts distinctive named entities (3+ char ALL-CAPS acronyms, MixedCase identifiers, and
/// mid-sentence TitleCase proper nouns) from the primary query stem (first non-empty line).
fn extract_stem_proper_entities(query_text: &str) -> HashSet<String> {
    let mut out: HashSet<String> = HashSet::new();
    let Some(stem) = query_text.lines().find(|l| !l.trim().is_empty()) else {
        return out;
    };
    let tokens: Vec<&str> = stem.split_whitespace().collect();
    for (idx, raw) in tokens.iter().enumerate() {
        let clean = raw.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_');
        let bytes = clean.as_bytes();
        if bytes.len() < 3 || bytes.len() > 32 {
            continue;
        }
        let is_all_caps = (3..=24).contains(&bytes.len())
            && bytes.iter().filter(|b| b.is_ascii_uppercase()).count() >= 3
            && !bytes.iter().any(|b| b.is_ascii_lowercase())
            && bytes
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
        let is_mixed_case = (4..=32).contains(&bytes.len())
            && bytes.iter().skip(1).any(|b| b.is_ascii_uppercase())
            && bytes.iter().any(|b| b.is_ascii_lowercase())
            && bytes
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
        let prev_breaks_sentence = idx == 0
            || tokens[idx - 1].ends_with(['.', '!', '?', ':', ';'])
            || raw.starts_with(['"', '\'', '(', '[', '\u{201C}', '\u{2018}']);
        let is_mid_proper = !prev_breaks_sentence
            && bytes.len() >= 4
            && bytes[0].is_ascii_uppercase()
            && bytes[1..].iter().any(|b| b.is_ascii_lowercase())
            && bytes.iter().all(|b| b.is_ascii_alphabetic() || *b == b'-');
        if is_all_caps || is_mixed_case || is_mid_proper {
            let words = extract_content_words(clean);
            if words.len() == 1 && words[0].len() >= 3 {
                let w = &words[0];
                if !matches!(
                    w.as_str(),
                    "january"
                        | "february"
                        | "march"
                        | "april"
                        | "june"
                        | "july"
                        | "august"
                        | "september"
                        | "october"
                        | "november"
                        | "december"
                        | "monday"
                        | "tuesday"
                        | "wednesday"
                        | "thursday"
                        | "friday"
                        | "saturday"
                        | "sunday"
                        | "table"
                        | "figure"
                        | "section"
                        | "chapter"
                        | "document"
                        | "documents"
                        | "paper"
                        | "papers"
                        | "report"
                        | "reports"
                        | "article"
                        | "articles"
                        | "true"
                        | "false"
                ) {
                    out.insert(words[0].clone());
                }
            }
        }
    }
    out
}

/// Returns `true` if `stmt` contains a dialogue line `Assistant: ... (<label>)` whose resolved
/// chosen answer matches `label` (case-insensitive ASCII). Zero allocations.
#[inline]
fn has_assistant_answer_label(stmt: &str, label: &str) -> bool {
    if !stmt.contains("Assistant:") {
        return false;
    }
    for line in stmt.lines() {
        if let Some(rest) = line.strip_prefix("Assistant:") {
            let t = rest.trim();
            if let Some(inner) = t.strip_suffix(')')
                && let Some(open) = inner.rfind('(')
                && inner[open + 1..].trim().eq_ignore_ascii_case(label)
            {
                return true;
            }
        }
    }
    false
}

/// Stage 1A: Okapi BM25 lexical scoring + query-IDF coverage + damped cross-turn context terms.
#[allow(clippy::too_many_arguments)]
fn score_stage1a_lexical(
    store: &OrbitalStore,
    query_text: &str,
    query_words: &[String],
    context_terms: &[String],
    window_floor: u64,
    exact_code_floor: u64,
    asks_aggregation: bool,
) -> LexicalStageResult {
    let n_docs = store.len().max(1) as f32;
    let avg_dl = store.avg_content_words();
    let bm25_k1 = 1.2_f32;
    let bm25_b = 0.65_f32;

    let store_len = store.len();
    #[derive(Clone, Copy, Default)]
    struct LexAcc {
        score: f32,
        matched_idf: f32,
        matched_terms: u32,
    }
    let mut acc = vec![LexAcc::default(); store_len];
    let mut touched: Vec<u32> = Vec::with_capacity(store_len.min(512));
    let mut rare_code_idf: HashMap<u64, f32> = HashMap::new();
    let mut rare_code_cnt: HashMap<u64, usize> = HashMap::new();
    let mut mod_code_idf: HashMap<u64, f32> = HashMap::new();
    let max_term_idf = ((n_docs + 0.5) / 0.5 + 1.0).ln().max(0.1);
    let mut query_term_idfs: Vec<f32> = Vec::with_capacity(query_words.len());
    let mut seen_q_words: HashSet<&str> = HashSet::with_capacity(query_words.len());

    let norm_query = crate::orbital::gate::normalize_lexical_text(query_text);
    let uppercase_hyphen_codes: HashSet<String> = norm_query
        .split(|c: char| !c.is_alphanumeric() && c != '-')
        .map(|s| s.trim_matches('-'))
        .filter(|s| is_uppercase_hyphen_code(s))
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let has_uppercase_hyphen_code = !uppercase_hyphen_codes.is_empty();

    let mut short_label_tokens: HashSet<String> = HashSet::new();
    if n_docs >= 40.0 && query_text.contains('\n') {
        let mut short_lines = 0usize;
        let mut short_line_tokens: Vec<String> = Vec::new();
        for line in query_text.lines() {
            let words = extract_content_words(line);
            let has_list_sep = line.contains(',') || line.contains('，') || line.contains('、');
            if words.len() == 1 || (has_list_sep && (2..=4).contains(&words.len())) {
                short_lines += 1;
                short_line_tokens.extend(words);
            }
        }
        if short_lines >= 3 {
            let candidates: HashSet<String> = short_line_tokens
                .into_iter()
                .filter(|w| w.len() >= 3 && w.chars().any(char::is_alphabetic))
                .collect();
            if candidates.len() >= 2 && candidates.len() <= 12 {
                short_label_tokens = candidates;
            }
        }
    }

    let distinctive_entities = if n_docs >= 40.0 {
        extract_distinctive_query_entities(query_text)
    } else {
        HashMap::new()
    };
    let stem_proper_entities = if n_docs >= 40.0 {
        extract_stem_proper_entities(query_text)
    } else {
        HashSet::new()
    };
    let stem_words: HashSet<String> = if n_docs >= 40.0 {
        query_text
            .lines()
            .find(|l| !l.trim().is_empty())
            .map(extract_content_words)
            .unwrap_or_default()
            .into_iter()
            .collect()
    } else {
        HashSet::new()
    };
    let mut matched_distinctive_count = 0usize;
    let mut matched_stem_proper_count = 0usize;
    let mut rare_label_postings: Vec<(f32, Vec<u64>)> = Vec::new();
    let mut answer_label_postings: Vec<Vec<u64>> = Vec::new();
    let mut starved_entity_candidates: Vec<(f32, Vec<u64>)> = Vec::new();
    let mut stem_proper_candidates: Vec<(f32, Vec<u64>)> = Vec::new();
    let mut rare_stem_candidates: Vec<(f32, Vec<u64>)> = Vec::new();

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
        let is_any_code =
            is_opaque_code_token(word) || uppercase_hyphen_codes.contains(word.as_str());
        let is_rare_code = n_docs >= 24.0 && is_any_code && df / n_docs <= 0.04 && idf >= 3.2;
        let is_mod_code =
            n_docs >= 24.0 && is_any_code && !is_rare_code && df / n_docs <= 0.25 && idf >= 1.2;
        let is_short_label = n_docs >= 40.0
            && !is_rare_code
            && short_label_tokens.contains(word.as_str());
        let is_rare_short_label = is_short_label && df / n_docs <= 0.06 && idf >= 2.8;
        let check_answer_label = is_short_label && short_label_tokens.len() <= 6;
        let ent_q_tf = distinctive_entities.get(word.as_str()).copied().unwrap_or(0);
        if ent_q_tf > 0 {
            matched_distinctive_count += 1;
        }
        let is_stem_proper = stem_proper_entities.contains(word.as_str());
        if is_stem_proper {
            matched_stem_proper_count += 1;
        }
        let is_rare_distinctive_ent = n_docs >= 40.0
            && ent_q_tf >= 2
            && !is_rare_code
            && !is_rare_short_label
            && df / n_docs <= 0.08
            && idf >= 2.6;
        let is_rare_stem_proper = n_docs >= 40.0
            && is_stem_proper
            && !is_rare_distinctive_ent
            && !is_rare_code
            && !is_rare_short_label
            && df / n_docs <= 0.10
            && idf >= 2.3;
        let is_rare_stem_term = n_docs >= 40.0
            && !is_any_code
            && !is_rare_short_label
            && word.len() >= 4
            && word.bytes().all(|b| b.is_ascii_alphabetic() || b == b'-')
            && stem_words.contains(word.as_str())
            && df / n_docs <= 0.04
            && idf >= 3.2;
        let mut label_recs: Vec<u64> = Vec::new();
        let mut ans_label_recs: Vec<u64> = Vec::new();
        let mut ent_recs: Vec<u64> = Vec::new();
        let mut stem_proper_recs: Vec<u64> = Vec::new();
        let mut rare_stem_recs: Vec<u64> = Vec::new();
        query_term_idfs.push(idf);
        let eff_floor = if is_rare_code || is_mod_code {
            exact_code_floor
        } else {
            window_floor
        };
        for &(rec_id, tf) in postings {
            let Some(meta) = store.meta(rec_id) else {
                continue;
            };
            if !is_recall_eligible(meta, eff_floor) {
                continue;
            }
            let tf_f = f32::from(tf);
            let dl = meta.content_word_count.max(1) as f32;
            let tf_sat = (tf_f * (bm25_k1 + 1.0))
                / (tf_f + bm25_k1 * (1.0 - bm25_b + bm25_b * (dl / avg_dl)));
            let idx = rec_id as usize;
            if idx < acc.len() {
                let a = &mut acc[idx];
                if a.matched_terms == 0 && a.score == 0.0 && a.matched_idf == 0.0 {
                    touched.push(rec_id as u32);
                }
                a.score += idf * tf_sat;
                a.matched_terms += 1;
                a.matched_idf += idf;
            }
            if is_rare_code {
                let cnt = rare_code_cnt.entry(rec_id).or_insert(0);
                if *cnt < 2 {
                    *cnt += 1;
                    *rare_code_idf.entry(rec_id).or_insert(0.0) += idf;
                }
            } else if is_mod_code {
                let entry = mod_code_idf.entry(rec_id).or_insert(0.0);
                *entry = (*entry + idf).min(3.5);
            }
            if is_rare_short_label {
                label_recs.push(rec_id);
            }
            if check_answer_label
                && let Some(rec) = store.get_loaded(rec_id)
                && has_assistant_answer_label(&rec.payload.statement, word)
            {
                ans_label_recs.push(rec_id);
            }
            if is_rare_distinctive_ent {
                ent_recs.push(rec_id);
            }
            if is_rare_stem_proper {
                stem_proper_recs.push(rec_id);
            }
            if is_rare_stem_term {
                rare_stem_recs.push(rec_id);
            }
        }
        if !label_recs.is_empty() {
            rare_label_postings.push((idf, label_recs));
        }
        if !ans_label_recs.is_empty() {
            answer_label_postings.push(ans_label_recs);
        }
        if !ent_recs.is_empty() {
            starved_entity_candidates.push((idf, ent_recs));
        }
        if !stem_proper_recs.is_empty() {
            stem_proper_candidates.push((idf, stem_proper_recs));
        }
        if !rare_stem_recs.is_empty() {
            rare_stem_candidates.push((idf, rare_stem_recs));
        }
    }

    // Only guard against entity starvation on comparative/multi-entity queries (`>= 2` matched
    // distinctive entities), plus protect ultra-rare natural-language stem concepts when opaque
    // rare-code bonuses inflate `top_score` and would otherwise crush them below MMR `min_gain`.
    let mut starved_pool: Vec<(f32, Vec<u64>)> = Vec::new();
    if matched_distinctive_count >= 2 {
        starved_pool.extend(starved_entity_candidates);
    }
    if matched_stem_proper_count >= 2 {
        starved_pool.extend(stem_proper_candidates);
    }
    if !rare_code_idf.is_empty() {
        starved_pool.extend(rare_stem_candidates);
    }
    starved_pool.sort_by(|a, b| b.0.total_cmp(&a.0));
    starved_pool.truncate(3);
    let starved_entity_postings: Vec<Vec<u64>> =
        starved_pool.into_iter().map(|(_, recs)| recs).collect();

    // Keep at most the 6 rarest candidate labels so multi-token label lists never flood the pool.
    if rare_label_postings.len() > 6 {
        rare_label_postings.sort_by(|a, b| b.0.total_cmp(&a.0));
        rare_label_postings.truncate(6);
    }
    let rare_label_postings: Vec<Vec<u64>> = rare_label_postings
        .into_iter()
        .map(|(_, recs)| recs)
        .collect();

    // Conjunctive opaque-code join: when a record matches a rare opaque code AND also
    // co-occurs with a queried moderate-df opaque code (e.g. entity ID + country/category ID),
    // boost its rare-code score so conjunctive joins outrank single-code partial matches.
    if !mod_code_idf.is_empty() && !rare_code_idf.is_empty() {
        for (rec_id, rare_val) in &mut rare_code_idf {
            if let Some(&mod_val) = mod_code_idf.get(rec_id) {
                *rare_val += (mod_val * 0.75).min(2.5);
            }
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
                let idx = rec_id as usize;
                if idx < acc.len() {
                    let a = &mut acc[idx];
                    if a.matched_terms == 0 && a.score == 0.0 && a.matched_idf == 0.0 {
                        touched.push(rec_id as u32);
                    }
                    a.score += 0.35 * idf * tf_sat;
                    a.matched_idf += 0.35 * idf;
                }
            }
        }
    }

    if asks_aggregation {
        for meta in store.metas() {
            if meta.is_summary {
                let idx = meta.id as usize;
                if idx < acc.len() {
                    let a = &mut acc[idx];
                    if a.matched_terms == 0 && a.score == 0.0 && a.matched_idf == 0.0 {
                        touched.push(meta.id as u32);
                    }
                    a.score += 18.0;
                }
            }
        }
    }

    let mut lex_scores: HashMap<u64, f32> = HashMap::with_capacity(touched.len());
    let mut matched_terms: HashMap<u64, usize> = HashMap::with_capacity(touched.len());
    let mut matched_idf: HashMap<u64, f32> = HashMap::with_capacity(touched.len());
    for idx_u32 in touched {
        let a = acc[idx_u32 as usize];
        let id = u64::from(idx_u32);
        lex_scores.insert(id, a.score);
        if a.matched_terms > 0 {
            matched_terms.insert(id, a.matched_terms as usize);
        }
        if a.matched_idf > 0.0 {
            matched_idf.insert(id, a.matched_idf);
        }
    }

    let mut clause_idf_cov: HashMap<u64, f32> = HashMap::new();
    let mut clause_top_bonus: HashMap<u64, f32> = HashMap::new();
    let mut has_enumerated_clauses = false;

    // Multi-clause lexical coverage: when a query contains >=3 substantial newline-separated
    // clauses (e.g., multi-part checklists, comparative bullets, or verification prompts),
    // evaluate each clause independently so a passage that cleanly answers one clause is not
    // crushed by global `idf_cov` or starved out by a single dominant clause.
    if n_docs >= 24.0 && (query_text.contains('\n') || query_text.contains("(1)")) {
        let mut clauses: Vec<Vec<String>> = Vec::new();
        let mut enum_count = 0usize;
        let mut push_clause = |seg: &str, force_enum: bool| -> bool {
            if clauses.len() >= 10 {
                return true;
            }
            let mut seen_line: HashSet<String> = HashSet::new();
            let mut words: Vec<String> = Vec::new();
            for_each_content_word(seg, |w| {
                if !seen_line.contains(w) {
                    let s = w.to_string();
                    seen_line.insert(s.clone());
                    words.push(s);
                }
            });
            if words.len() >= 4 {
                if force_enum || is_enumerated_clause_line(seg) {
                    enum_count += 1;
                }
                clauses.push(words);
            }
            clauses.len() >= 10
        };
        'lines: for line in query_text.lines() {
            if let Some(inline_segs) = split_inline_enumerated_clauses(line) {
                for seg in inline_segs {
                    if push_clause(seg, true) {
                        break 'lines;
                    }
                }
            } else if push_clause(line, false) {
                break;
            }
        }
        has_enumerated_clauses = enum_count >= 3;
        if clauses.len() >= 3 {
            // Count how many clauses share each word so shared stem/boilerplate words
            // don't dilute clause-specific distinctiveness.
            let mut word_clause_df: HashMap<&str, usize> = HashMap::new();
            for cl in &clauses {
                for w in cl {
                    *word_clause_df.entry(w.as_str()).or_insert(0) += 1;
                }
            }
            let max_shared = (clauses.len() / 2).max(1);
            let mut cl_acc = vec![LexAcc::default(); store_len];
            let mut cl_touched: Vec<u32> = Vec::with_capacity(store_len.min(256));
            for cl in &clauses {
                let distinct_words: Vec<&str> = cl
                    .iter()
                    .map(String::as_str)
                    .filter(|w| word_clause_df.get(w).copied().unwrap_or(0) <= max_shared)
                    .collect();
                if distinct_words.len() < 3 {
                    continue;
                }
                cl_touched.clear();
                let mut cl_term_idfs: Vec<f32> = Vec::with_capacity(distinct_words.len());

                for &w in &distinct_words {
                    let Some(postings) = store.inverted_postings(w) else {
                        cl_term_idfs.push(max_term_idf * 0.75);
                        continue;
                    };
                    let df = postings.len() as f32;
                    let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.1);
                    cl_term_idfs.push(idf);
                    for &(rec_id, tf) in postings {
                        let Some(meta) = store.meta(rec_id) else {
                            continue;
                        };
                        if !is_recall_eligible(meta, window_floor) {
                            continue;
                        }
                        let idx = rec_id as usize;
                        if idx >= cl_acc.len() {
                            continue;
                        }
                        let tf_f = f32::from(tf);
                        let dl = meta.content_word_count.max(1) as f32;
                        let tf_sat = (tf_f * (bm25_k1 + 1.0))
                            / (tf_f + bm25_k1 * (1.0 - bm25_b + bm25_b * (dl / avg_dl)));
                        let a = &mut cl_acc[idx];
                        if a.matched_terms == 0 {
                            cl_touched.push(rec_id as u32);
                        }
                        a.score += idf * tf_sat;
                        a.matched_idf += idf;
                        a.matched_terms += 1;
                    }
                }
                cl_term_idfs.sort_by(|a, b| b.total_cmp(a));
                let cl_total_idf = cl_term_idfs.iter().take(5).sum::<f32>().max(1.0);

                // Keep ONLY the #1 high-precision lexical representative per distinct clause
                // so underserved clauses gain representation without flooding the pool.
                let mut best: Option<(u64, LexAcc)> = None;
                for &idx_u32 in &cl_touched {
                    let a = cl_acc[idx_u32 as usize];
                    cl_acc[idx_u32 as usize] = LexAcc::default();
                    let id = u64::from(idx_u32);
                    let replace = match best {
                        None => true,
                        Some((bid, ba)) => {
                            a.score > ba.score || (a.score == ba.score && id < bid)
                        }
                    };
                    if replace {
                        best = Some((id, a));
                    }
                }
                if let Some((rec_id, ba)) = best {
                    let cov = (ba.matched_idf / cl_total_idf).clamp(0.0, 1.0);
                    if ba.matched_terms >= 3 && cov >= 0.45 && ba.score >= 5.0 {
                        let entry_cov = clause_idf_cov.entry(rec_id).or_insert(0.0);
                        *entry_cov = entry_cov.max(cov);
                        let cl_conf = (ba.score / (ba.score + 3.5)).clamp(0.0, 1.0)
                            * (0.15 + 0.85 * cov);
                        let entry_b = clause_top_bonus.entry(rec_id).or_insert(0.0);
                        *entry_b = entry_b.max(cl_conf);
                    }
                }
            }
        }
    }

    LexicalStageResult {
        scores: lex_scores,
        matched_terms,
        matched_idf,
        rare_code_idf,
        rare_label_postings,
        answer_label_postings,
        starved_entity_postings,
        clause_idf_cov,
        clause_top_bonus,
        has_enumerated_clauses,
        has_uppercase_hyphen_code,
        query_total_idf,
    }
}

struct DenseSubqueryList {
    weight: f32,
    raw_peak: f32,
    ranked: Vec<(u64, f32)>,
}

type RankedDenseLists = Vec<DenseSubqueryList>;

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
        let q_slices: Vec<&[f32]> = q_embs_norm.iter().map(|(v, _)| v.as_slice()).collect();
        let mut all_raw_scores = vec![0.0_f32; q_slices.len() * num_slots];
        score_slab_batch_parallel(&q_slices, emb_slab, dim, num_slots, &mut all_raw_scores);

        let mut sem_lists = Vec::with_capacity(q_embs_norm.len());
        let mut centered_lists = Vec::with_capacity(q_embs_norm.len());
        let min_cos = cfg.recall_min_semantic_cosine;

        for (qi, (q_vec, q_weight)) in q_embs_norm.iter().enumerate() {
            let raw_scores = &all_raw_scores[qi * num_slots..(qi + 1) * num_slots];

            let mut ranked_raw: Vec<(u64, f32)> = Vec::new();
            let mut ranked_ctr: Vec<(u64, f32)> = Vec::new();
            let mut raw_peak = f32::NEG_INFINITY;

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
                    raw_peak = raw_peak.max(raw_cos);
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
                    raw_peak = raw_peak.max(raw_cos);
                    if raw_cos >= min_cos {
                        ranked_raw.push((meta.id, raw_cos));
                    }
                }
            }

            let raw_peak = if raw_peak.is_finite() { raw_peak } else { 0.0 };
            let cmp_desc = |a: &(u64, f32), b: &(u64, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
            if ranked_raw.len() > pool_cap {
                ranked_raw.select_nth_unstable_by(pool_cap, cmp_desc);
                ranked_raw.truncate(pool_cap);
            }
            ranked_raw.sort_unstable_by(cmp_desc);
            if !ranked_raw.is_empty() {
                sem_lists.push(DenseSubqueryList {
                    weight: *q_weight,
                    raw_peak,
                    ranked: ranked_raw,
                });
            }
            if !ranked_ctr.is_empty() {
                if ranked_ctr.len() > pool_cap {
                    ranked_ctr.select_nth_unstable_by(pool_cap, cmp_desc);
                    ranked_ctr.truncate(pool_cap);
                }
                ranked_ctr.sort_unstable_by(cmp_desc);
                centered_lists.push(DenseSubqueryList {
                    weight: *q_weight,
                    raw_peak,
                    ranked: ranked_ctr,
                });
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
        let mut raw_peak = f32::NEG_INFINITY;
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
            raw_peak = raw_peak.max(raw_cos);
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
        let raw_peak = if raw_peak.is_finite() { raw_peak } else { 0.0 };
        ranked_raw.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked_raw.truncate(pool_cap);
        if !ranked_raw.is_empty() {
            sem_lists.push(DenseSubqueryList {
                weight: *q_weight,
                raw_peak,
                ranked: ranked_raw,
            });
        }
        if !ranked_ctr.is_empty() {
            ranked_ctr.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ranked_ctr.truncate(pool_cap);
            centered_lists.push(DenseSubqueryList {
                weight: *q_weight,
                raw_peak,
                ranked: ranked_ctr,
            });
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
        let mut scores = lex.scores;
        for (&id, &rare_idf) in &lex.rare_code_idf {
            *scores.entry(id).or_insert(0.0) += 2.0 * rare_idf.min(9.0);
        }
        return FusionStageResult {
            scores,
            lex_conf_map,
            matched_terms: lex.matched_terms,
            hybrid_active: false,
        };
    }

    let multi_query = sem_lists.len() > 1 || centered_lists.len() > 1;
    let max_raw_peak = sem_lists
        .iter()
        .chain(centered_lists.iter())
        .map(|l| l.raw_peak)
        .fold(0.0_f32, f32::max);
    let max_margin = (max_raw_peak - cfg.recall_min_semantic_cosine).max(1e-6);
    let subquery_gate = |raw_peak: f32| -> f32 {
        if !multi_query {
            return 1.0;
        }
        // Keep caller weights unchanged for grounded sub-queries (rel >= 0.65); smoothly damp
        // content-free or off-corpus sub-queries whose peak cosine margin lags far behind.
        let margin = (raw_peak - cfg.recall_min_semantic_cosine).max(0.0);
        let rel = (margin / max_margin).clamp(0.0, 1.0);
        (rel / 0.65).clamp(0.0, 1.0).powi(3)
    };
    let sem_gates: Vec<(f32, f32)> = sem_lists
        .iter()
        .map(|l| {
            let g = subquery_gate(l.raw_peak);
            (l.weight * g, g)
        })
        .collect();
    let allow_clause_lift = !multi_query
        || sem_gates.first().is_none_or(|&(_, g)| g < 0.50)
        || lex.has_enumerated_clauses;

    let mut lex_ranked: Vec<(u64, f32)> = lex.scores.into_iter().collect();
    lex_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    lex_ranked.truncate(pool_cap);

    let mut fused: HashMap<u64, f32> = HashMap::with_capacity(lex_ranked.len() + pool_cap);
    for (rank, &(id, lex_raw)) in lex_ranked.iter().enumerate() {
        let rare_idf = lex.rare_code_idf.get(&id).copied().unwrap_or(0.0);
        let clause_cov = if allow_clause_lift {
            lex.clause_idf_cov.get(&id).copied().unwrap_or(0.0)
        } else {
            0.0
        };
        let raw_idf_cov =
            (lex.matched_idf.get(&id).copied().unwrap_or(0.0) / lex.query_total_idf).clamp(0.0, 1.0);
        let mut idf_cov = raw_idf_cov.max(clause_cov);
        if rare_idf > 0.0 {
            idf_cov = idf_cov.max((rare_idf / 6.0).clamp(0.55, 1.0));
        }
        let lex_conf = (lex_raw / (lex_raw + 3.5)).clamp(0.0, 1.0) * (0.15 + 0.85 * idf_cov);
        lex_conf_map.insert(id, lex_conf);
        let rrf =
            lex_conf * cfg.recall_lexical_weight * 100.0 / (cfg.recall_rrf_k + rank as f32 + 1.0);
        let exact_bonus = 0.08 * lex_conf * lex_raw.min(24.0);
        let rare_code_bonus = 2.0 * rare_idf.min(9.0);
        *fused.entry(id).or_insert(0.0) += rrf + exact_bonus + rare_code_bonus;
    }

    // Never allow `lex_ranked.truncate(pool_cap)` to silently drop rare opaque-code matches on
    // large 256K-1M+ corpora where verbose prose distractors outrank terse ID/JSON chunks in BM25.
    for (&id, &rare_idf) in &lex.rare_code_idf {
        if lex_conf_map.contains_key(&id) {
            continue;
        }
        let idf_cov = (rare_idf / 6.0).clamp(0.55, 1.0);
        let lex_conf = (rare_idf / (rare_idf + 3.5)).clamp(0.0, 1.0) * (0.15 + 0.85 * idf_cov);
        lex_conf_map.insert(id, lex_conf);
        let rrf = lex_conf * cfg.recall_lexical_weight * 100.0
            / (cfg.recall_rrf_k + pool_cap as f32 + 1.0);
        let rare_code_bonus = 2.0 * rare_idf.min(9.0);
        *fused.entry(id).or_insert(0.0) += rrf + rare_code_bonus;
    }

    let total_qw: f32 = sem_gates.iter().map(|&(ew, _)| ew).sum();
    let qw_denom = if multi_query {
        total_qw.max(1e-6)
    } else {
        total_qw.max(1.0)
    };
    let sem_eff_scale = sem_gates
        .iter()
        .map(|&(_, g)| g)
        .sum::<f32>()
        .clamp(1.0, sem_lists.len() as f32)
        .sqrt()
        .min(1.6);
    for (list, &(eff_w, _)) in sem_lists.iter().zip(sem_gates.iter()) {
        if eff_w <= 0.0 {
            continue;
        }
        let norm_w = (eff_w / qw_denom) * sem_eff_scale;
        for (rank, &(id, cos)) in list.ranked.iter().enumerate() {
            let rrf = cfg.recall_semantic_weight * 100.0 / (cfg.recall_rrf_k + rank as f32 + 1.0);
            let cos_margin = (cos - cfg.recall_min_semantic_cosine).max(0.0);
            *fused.entry(id).or_insert(0.0) += norm_w * (rrf + 4.0 * cos_margin);
        }
    }

    if !centered_lists.is_empty() {
        let hub_weight = (1.15 - 3.2 * (max_raw_peak - 0.42).max(0.0)).clamp(0.35, 1.15);
        let ctr_gates: Vec<(f32, f32)> = centered_lists
            .iter()
            .map(|l| {
                let g = subquery_gate(l.raw_peak);
                (l.weight * g, g)
            })
            .collect();
        let total_cw: f32 = ctr_gates.iter().map(|&(ew, _)| ew).sum();
        let cw_denom = if multi_query {
            total_cw.max(1e-6)
        } else {
            total_cw.max(1.0)
        };
        let ctr_eff_scale = ctr_gates
            .iter()
            .map(|&(_, g)| g)
            .sum::<f32>()
            .clamp(1.0, centered_lists.len() as f32)
            .sqrt()
            .min(1.6);
        for (list, &(eff_w, _)) in centered_lists.iter().zip(ctr_gates.iter()) {
            if eff_w <= 0.0 {
                continue;
            }
            let norm_w = hub_weight * (eff_w / cw_denom) * ctr_eff_scale;
            for (rank, &(id, ctr_cos)) in list.ranked.iter().enumerate() {
                let rrf =
                    cfg.recall_semantic_weight * 100.0 / (cfg.recall_rrf_k + rank as f32 + 1.0);
                let ctr_margin = (ctr_cos - 0.14).max(0.0);
                *fused.entry(id).or_insert(0.0) += norm_w * (rrf + 4.0 * ctr_margin);
            }
        }
    }

    // Zero-spike underserved-clause lift: on multi-clause queries, lift the top-1 high-confidence
    // lexical representative of any starved clause strictly below `0.84 * top_fused` (zero spike).
    // When the primary stem is grounded (`!allow_clause_lift`), only rescue genuinely starved
    // high-confidence clause hits (`cl_conf >= 0.72` and fused score `< 0.62 * top_fused`).
    if !lex.clause_top_bonus.is_empty() {
        let top_fused = fused.values().copied().fold(0.0_f32, f32::max);
        if top_fused > 0.0 {
            for (&rec_id, &cl_conf) in &lex.clause_top_bonus {
                if allow_clause_lift {
                    let target = top_fused * (0.55 + 0.30 * cl_conf).min(0.84);
                    let entry = fused.entry(rec_id).or_insert(0.0);
                    if *entry < target {
                        *entry += 0.85 * (target - *entry);
                    }
                } else if cl_conf >= 0.72 {
                    let cur = fused.get(&rec_id).copied().unwrap_or(0.0);
                    if cur < top_fused * 0.62 {
                        let target = top_fused * 0.78;
                        fused.insert(rec_id, cur + 0.85 * (target - cur));
                    }
                }
            }
        }
    }

    // Zero-spike few-shot answer-label coverage: on short-label classification queries over
    // labeled dialogue demonstrations, ensure each queried candidate label gets up to 2 highest-
    // scoring demonstrations where that label was the chosen `Assistant:` answer (strictly below
    // `0.86 * top_fused`, zero spike).
    if !lex.answer_label_postings.is_empty() {
        let top_fused = fused.values().copied().fold(0.0_f32, f32::max);
        if top_fused > 0.0 {
            let target = top_fused * 0.86;
            let mut picked_ans: HashSet<u64> = HashSet::new();
            for postings in &lex.answer_label_postings {
                let mut scored: Vec<(u64, f32)> = postings
                    .iter()
                    .copied()
                    .map(|id| (id, fused.get(&id).copied().unwrap_or(0.0)))
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut added = 0usize;
                for &(rec_id, _) in &scored {
                    if picked_ans.insert(rec_id) {
                        let entry = fused.entry(rec_id).or_insert(0.0);
                        if *entry < target {
                            *entry = target;
                        }
                        added += 1;
                        if added >= 2 {
                            break;
                        }
                    }
                }
            }
        }
    }

    // Zero-spike rare short-label lift: when a query lists >=3 single-token or short-tuple
    // candidate labels (e.g. taxonomy codes, enum values, or symbols) that are rare in the
    // corpus (`df/N <= 0.06, idf >= 2.8`), ensure the highest-scoring semantic/lexical exemplar
    // for each queried label is represented strictly below `0.80 * top_fused` (zero spike).
    if !lex.rare_label_postings.is_empty() {
        let top_fused = fused.values().copied().fold(0.0_f32, f32::max);
        if top_fused > 0.0 {
            let target = top_fused * 0.80;
            for postings in &lex.rare_label_postings {
                let best = postings
                    .iter()
                    .copied()
                    .max_by(|a, b| {
                        let sa = fused.get(a).copied().unwrap_or(0.0);
                        let sb = fused.get(b).copied().unwrap_or(0.0);
                        sa.total_cmp(&sb).then_with(|| b.cmp(a))
                    });
                if let Some(best_id) = best {
                    let entry = fused.entry(best_id).or_insert(0.0);
                    if *entry < target {
                        *entry = target;
                    }
                }
            }
        }
    }

    // Zero-spike starved-entity coverage lift: on multi-entity/comparative queries where a
    // repeated rare distinctive entity (`q_tf >= 2`, `df/N <= 0.08`, `idf >= 2.6`) is completely
    // absent from the top-8 fused hits (monopolized by a higher-frequency sibling entity/document),
    // lift its single highest-scoring candidate strictly below `0.80 * top_fused` (zero spike).
    if !lex.starved_entity_postings.is_empty() {
        let mut top_ranked: Vec<(u64, f32)> = fused.iter().map(|(&id, &s)| (id, s)).collect();
        top_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if let Some(&(_, top_fused)) = top_ranked.first()
            && top_fused > 0.0
        {
            let top8: Vec<u64> = top_ranked.iter().take(8).map(|&(id, _)| id).collect();
            let target = top_fused * 0.80;
            for postings in &lex.starved_entity_postings {
                if top8.iter().any(|id| postings.contains(id)) {
                    continue;
                }
                let best = postings.iter().copied().max_by(|a, b| {
                    let sa = fused.get(a).copied().unwrap_or(0.0);
                    let sb = fused.get(b).copied().unwrap_or(0.0);
                    sa.total_cmp(&sb).then_with(|| b.cmp(a))
                });
                if let Some(best_id) = best {
                    let entry = fused.entry(best_id).or_insert(0.0);
                    if *entry < target {
                        *entry = target;
                    }
                }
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
#[allow(clippy::too_many_arguments)]
fn expand_stage2_graph(
    store: &OrbitalStore,
    scores: &mut HashMap<u64, f32>,
    window_floor: u64,
    hybrid_active: bool,
    asks_history: bool,
    query_has_opaque_code: bool,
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
        for (seed_idx, &(seed_id, seed_score)) in frontier.iter().enumerate() {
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
                    let is_foreign_key_bridge = hybrid_active
                        && query_has_opaque_code
                        && hop == 1
                        && seed_idx < 2
                        && neighbors.len() >= 2
                        && neighbors.len() <= 5
                        && is_opaque_code_token(ent);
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
                            if asks_history && retired_nbrs.len() >= 16 {
                                break;
                            }
                        } else {
                            if active_nbrs.len() < 16 {
                                active_nbrs.push(nbr_id);
                            }
                            if !asks_history && active_nbrs.len() >= 16 {
                                break;
                            }
                        }
                    }
                    let boost = if is_foreign_key_bridge {
                        let fk_decay = 1.0 / (1.0 + 0.15 * (neighbors.len().saturating_sub(2) as f32));
                        seed_score * 0.72 * fk_decay
                    } else {
                        seed_score * ent_scale * decay * fanout_scale
                    };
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
                && nm.timestamp_day.abs_diff(seed_day) == 1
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
    let mut query_bigram_ids: HashMap<(&str, &str), usize> = HashMap::new();
    let mut query_bg_first: HashSet<&str> = HashSet::new();
    for w in query_words.windows(2) {
        if w[0] != w[1] {
            let next_id = query_bigram_ids.len();
            query_bigram_ids.entry((w[0].as_str(), w[1].as_str())).or_insert(next_id);
            query_bg_first.insert(w[0].as_str());
        }
    }
    let mut seen_bg_gen: Vec<u32> = vec![0; query_bigram_ids.len()];
    let mut bg_gen: u32 = 0;
    let mut prev_word = String::with_capacity(32);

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

        if !query_bigram_ids.is_empty() && coverage >= 2.0 {
            bg_gen = bg_gen.wrapping_add(1);
            if bg_gen == 0 {
                seen_bg_gen.fill(0);
                bg_gen = 1;
            }
            prev_word.clear();
            let mut prev_can_start = false;
            let mut matched_cnt = 0usize;
            for_each_content_word(&rec.payload.statement, |word| {
                if prev_can_start
                    && let Some(&bg_idx) = query_bigram_ids.get(&(prev_word.as_str(), word))
                    && seen_bg_gen[bg_idx] != bg_gen
                {
                    seen_bg_gen[bg_idx] = bg_gen;
                    matched_cnt += 1;
                }
                prev_can_start = query_bg_first.contains(word);
                if prev_can_start {
                    prev_word.clear();
                    prev_word.push_str(word);
                }
            });
            let bg = (matched_cnt as f32).min(6.0);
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

    // Embedded multi-chunk table continuity: when a top-2 candidate is an embedded report/PDF
    // table chunk (either its opening `Table N...` chunk or a continuation `[Table N ...]`
    // chunk, excluding whole-file `[Table Columns: ...]`), lift immediate continuation chunks
    // of the same table (`abs_diff <= 2`) strictly below the seed score so numeric data rows
    // aren't starved by caption-only top chunks or breadcrumb MMR similarity.
    let table_seeds: Vec<(u64, f32, String)> = ranked
        .iter()
        .take(2)
        .filter_map(|job| {
            let key = embedded_table_key(&job.statement)?;
            Some((job.record_id, job.score, key))
        })
        .collect();
    if !table_seeds.is_empty() {
        let mut lifted = false;
        for job in &mut ranked {
            let Some(hdr_key) = embedded_table_breadcrumb_key(&job.statement) else {
                continue;
            };
            for (seed_id, seed_score, seed_key) in &table_seeds {
                if job.record_id != *seed_id
                    && job.record_id.abs_diff(*seed_id) <= 2
                    && hdr_key == *seed_key
                {
                    let floor = seed_score * 0.72;
                    if job.score < floor {
                        job.score = floor;
                        lifted = true;
                    }
                }
            }
        }
        if lifted {
            ranked.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| b.true_pos.cmp(&a.true_pos))
            });
        }
    }

    // High-relevance Rank-1 boundary continuity: when the #1 passage straddles a chunk boundary
    // and an immediate non-summary neighbor (`abs_diff == 1`, same role) is already a top-10
    // contender (`ranked[1..10]`, `>= 0.78 * top_score`), lift it strictly below Rank #1
    // (`0.90 * top_score`, zero spike) so MMR redundancy against topical peers cannot drop the
    // other half of the primary answer without promoting deep flat-score tail candidates.
    if hybrid_active
        && store.len() >= 24
        && let Some(r1) = ranked.first()
        && r1.score > 0.0
        && !store.meta(r1.record_id).is_some_and(|m| m.is_summary)
    {
        let r1_id = r1.record_id;
        let r1_role = r1.role;
        let r1_score = r1.score;
        let min_rel_score = r1_score * 0.78;
        let floor = r1_score * 0.90;
        let mut lifted = false;
        for job in ranked.iter_mut().skip(1).take(9) {
            if job.record_id.abs_diff(r1_id) == 1
                && job.role == r1_role
                && job.score >= min_rel_score
                && job.score < floor
                && !store.meta(job.record_id).is_some_and(|m| m.is_summary)
            {
                job.score = floor;
                lifted = true;
            }
        }
        if lifted {
            ranked.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| b.true_pos.cmp(&a.true_pos))
            });
        }
    }

    ranked
}

/// Extracts a normalized embedded table identifier (e.g. `"table 1"`, `"table 5-8"`, `"table a.1"`)
/// from a continuation breadcrumb `[Table ...]` (excluding whole-file `[Table Columns: ...]`).
fn embedded_table_breadcrumb_key(stmt: &str) -> Option<String> {
    let first = stmt.lines().next()?.trim();
    if (first.starts_with("[Table ") || first.starts_with("[TABLE "))
        && !first.starts_with("[Table Columns:")
        && first.ends_with(']')
    {
        let inner = &first[1..first.len() - 1];
        parse_table_id_token(inner)
    } else {
        None
    }
}

/// Extracts a normalized embedded table identifier from either a continuation breadcrumb
/// `[Table N ...]` or an opening chunk containing a `Table N.` / `Table N:` / `Table N-M` line.
fn embedded_table_key(stmt: &str) -> Option<String> {
    if let Some(k) = embedded_table_breadcrumb_key(stmt) {
        return Some(k);
    }
    for line in stmt.lines().take(24) {
        let trimmed = line.trim();
        if (trimmed.starts_with("Table ") || trimmed.starts_with("TABLE "))
            && trimmed.len() <= 180
            && let Some(k) = parse_table_id_token(trimmed)
        {
            return Some(k);
        }
    }
    None
}

fn parse_table_id_token(line: &str) -> Option<String> {
    let rest = line
        .strip_prefix("Table ")
        .or_else(|| line.strip_prefix("TABLE "))?;
    let tok = rest.split_whitespace().next()?.trim_end_matches(['.', ':', ')']);
    if tok.is_empty() || tok.len() > 10 || !tok.bytes().any(|b| b.is_ascii_digit()) {
        return None;
    }
    if !tok
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
    {
        return None;
    }
    Some(format!("table {}", tok.to_ascii_lowercase()))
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
        || lower_q.contains("frequently")
        || lower_q.contains("most ")
        || lower_q.contains("least ")
        || lower_q.contains("highest")
        || lower_q.contains("lowest")
        || lower_q.contains("maximum")
        || lower_q.contains("minimum")
        || lower_q.contains("average")
        || lower_q.contains("mean ")
        || lower_q.contains("median")
        || lower_q.contains("total")
        || lower_q.contains("how many")
        || lower_q.contains("number of")
        || lower_q.contains("percentage")
        || lower_q.contains("proportion")
        || lower_q.contains("unique")
        || lower_q.contains("distinct")
        || lower_q.contains("overall")
        || lower_q.contains("breakdown")
        || lower_q.contains("distribution")
        || lower_q.contains("summary");

    let window_floor = true_len.saturating_sub(live_recent_span);
    // When callers estimate chunk `true_pos` from overlapping/breadcrumbed byte lengths,
    // `max_stored_pos` can overshoot `true_len`, blacking out exact opaque identifiers
    // (entity IDs, ticket/error codes, commit hashes) in the final ~20% of long documents.
    // Rescale `live_recent_span` into the store's position span for exact opaque-code matches
    // so only records genuinely inside the live window are excluded.
    let exact_code_floor = if window_floor > 0 && store.len() >= 16 {
        let mut min_pos = u64::MAX;
        let mut max_pos = 0u64;
        for m in store.metas() {
            if !m.is_summary {
                min_pos = min_pos.min(m.true_pos);
                max_pos = max_pos.max(m.true_pos);
            }
        }
        if max_pos > true_len && min_pos < window_floor {
            let true_span = true_len.saturating_sub(min_pos).max(1);
            let stored_span = max_pos.saturating_sub(min_pos);
            let live_in_stored = ((u128::from(live_recent_span) * u128::from(stored_span))
                / u128::from(true_span)) as u64;
            max_pos.saturating_sub(live_in_stored).max(window_floor)
        } else {
            window_floor
        }
    } else {
        window_floor
    };
    let pool_cap = (cfg.recall_max_records * 12).max(192);

    let lex = score_stage1a_lexical(
        store,
        query_text,
        &query_words,
        context_terms,
        window_floor,
        exact_code_floor,
        asks_aggregation,
    );
    let has_uppercase_hyphen_code = lex.has_uppercase_hyphen_code;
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

    let query_has_opaque_code =
        has_uppercase_hyphen_code || query_words.iter().any(|w| is_opaque_code_token(w));
    expand_stage2_graph(
        store,
        &mut scores,
        window_floor,
        hybrid_active,
        asks_history,
        query_has_opaque_code,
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
    let mut selected: Vec<RehydrateJob> = Vec::new();
    let mut est_tokens = 0usize;

    if !use_mmr {
        for job in ranked {
            if selected.len() >= cfg.recall_max_records {
                break;
            }
            if selected
                .iter()
                .any(|s| s.statement.len() >= job.statement.len() && s.statement.contains(job.statement.as_str()))
            {
                continue;
            }
            if let Some(sub_idx) = selected
                .iter()
                .position(|s| job.statement.len() > s.statement.len() && job.statement.contains(s.statement.as_str()))
            {
                let old_toks = job_est_tokens(&selected[sub_idx].statement);
                let new_toks = job_est_tokens(&job.statement);
                let delta_toks = new_toks.saturating_sub(old_toks);
                if est_tokens + delta_toks <= cfg.recalled_cap {
                    est_tokens = est_tokens.saturating_sub(old_toks) + new_toks;
                    let keep_score = selected[sub_idx].score.max(job.score);
                    let mut upgraded = job;
                    upgraded.score = keep_score;
                    selected[sub_idx] = upgraded;
                    continue;
                }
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

        let pair_sim = |cand_id: u64,
                        cand_emb: &[f32],
                        hc: f32,
                        dc: f32,
                        sid: u64,
                        se: &[f32],
                        hs: f32,
                        ds: f32|
         -> f32 {
            if se.len() != cand_emb.len() {
                return 0.0;
            }
            let raw = dot_slice(cand_emb, se).clamp(0.0, 1.0);
            let use_ctr = centroid.as_ref().is_some_and(|c| c.len() == cand_emb.len());
            let mut sim = if use_ctr {
                ((raw - mmr_beta * hc * hs) / (dc * ds)).clamp(0.0, 1.0)
            } else {
                raw
            };
            // Mildly relax penalty for genuine adjacent continuation chunks (not near-dups).
            if raw < 0.94 && cand_id.abs_diff(sid) == 1 {
                sim *= 0.55;
            }
            sim
        };

        // Precompute candidate embedding stats once and maintain incremental max similarity
        // against selected embeddings in O(K * N * D) instead of O(K^2 * N * D).
        let cand_embs: Vec<Option<(&[f32], f32, f32)>> = ranked
            .iter()
            .map(|job| {
                store.embedding(job.record_id).map(|emb| {
                    let (h, d) = emb_stats(emb);
                    (emb, h, d)
                })
            })
            .collect();
        let mut cand_max_sim: Vec<f32> = vec![0.0; ranked.len()];

        // Always lock in Rank #1 first.
        let first_toks = job_est_tokens(&ranked[0].statement);
        used[0] = true;
        est_tokens += first_toks;
        if let Some((emb, h, d)) = cand_embs[0] {
            let sid = ranked[0].record_id;
            selected_embs.push((sid, emb, h, d));
            for (idx, job) in ranked.iter().enumerate() {
                if used[idx] {
                    continue;
                }
                if let Some((ce, hc, dc)) = cand_embs[idx] {
                    let s = pair_sim(job.record_id, ce, hc, dc, sid, emb, h, d);
                    if s > cand_max_sim[idx] {
                        cand_max_sim[idx] = s;
                    }
                }
            }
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
                let mmr = lambda * rel - (1.0 - lambda) * cand_max_sim[idx];
                if mmr > best_mmr {
                    best_mmr = mmr;
                    best_idx = Some(idx);
                }
            }
            let Some(pick) = best_idx else {
                break;
            };
            // Verbatim subsumption deduplication: never pack a chunk whose entire text is already
            // contained verbatim in a selected chunk, and upgrade in place when a new candidate
            // strictly contains an already-selected chunk (reclaiming its duplicate tokens).
            let pick_stmt = ranked[pick].statement.as_str();
            if selected
                .iter()
                .any(|s| s.statement.len() >= pick_stmt.len() && s.statement.contains(pick_stmt))
            {
                used[pick] = true;
                continue;
            }
            if let Some(sub_idx) = selected
                .iter()
                .position(|s| pick_stmt.len() > s.statement.len() && pick_stmt.contains(s.statement.as_str()))
            {
                let old_toks = job_est_tokens(&selected[sub_idx].statement);
                let new_toks = job_est_tokens(pick_stmt);
                let delta_toks = new_toks.saturating_sub(old_toks);
                if est_tokens + delta_toks <= cfg.recalled_cap {
                    used[pick] = true;
                    est_tokens = est_tokens.saturating_sub(old_toks) + new_toks;
                    let keep_score = selected[sub_idx].score.max(ranked[pick].score);
                    let mut upgraded = ranked[pick].clone();
                    upgraded.score = keep_score;
                    let old_id = selected[sub_idx].record_id;
                    selected[sub_idx] = upgraded;
                    if let Some((emb, h, d)) = cand_embs[pick] {
                        let new_id = ranked[pick].record_id;
                        if let Some(slot) = selected_embs.iter_mut().find(|e| e.0 == old_id) {
                            *slot = (new_id, emb, h, d);
                        } else {
                            selected_embs.push((new_id, emb, h, d));
                        }
                        // Recompute cached max_sim after replacing an existing selected embedding.
                        for (idx, job) in ranked.iter().enumerate() {
                            if used[idx] {
                                continue;
                            }
                            cand_max_sim[idx] = if let Some((ce, hc, dc)) = cand_embs[idx] {
                                selected_embs
                                    .iter()
                                    .map(|&(sid, se, hs, ds)| {
                                        pair_sim(job.record_id, ce, hc, dc, sid, se, hs, ds)
                                    })
                                    .fold(0.0_f32, f32::max)
                            } else {
                                0.0
                            };
                        }
                    }
                    continue;
                }
            }
            // Stop cleanly once the next highest-MMR candidate exceeds the remaining budget,
            // rather than scanning down the tail for an artificially short outlier chunk.
            let pick_tokens = job_est_tokens(pick_stmt);
            if est_tokens + pick_tokens > cfg.recalled_cap {
                break;
            }
            // On large recall budgets, stop adding low-marginal-utility tail distractors once
            // at least 6 passages and 1,536 tokens are packed; use a slightly gentler floor for
            // slots 7-8 so rank-1 spikes don't starve high-relevance hits while keeping strict
            // tail pruning from slot 9 onward.
            let eff_min_gain = if selected.len() < 8 {
                cfg.recall_mmr_min_gain.min(0.38)
            } else {
                cfg.recall_mmr_min_gain
            };
            if cfg.recall_mmr_min_gain > 0.0
                && cfg.recalled_cap >= 2048
                && selected.len() >= 6
                && est_tokens >= 1536
                && best_mmr < eff_min_gain
            {
                break;
            }
            used[pick] = true;
            est_tokens += pick_tokens;
            if let Some((emb, h, d)) = cand_embs[pick] {
                let sid = ranked[pick].record_id;
                selected_embs.push((sid, emb, h, d));
                for (idx, job) in ranked.iter().enumerate() {
                    if used[idx] {
                        continue;
                    }
                    if let Some((ce, hc, dc)) = cand_embs[idx] {
                        let s = pair_sim(job.record_id, ce, hc, dc, sid, emb, h, d);
                        if s > cand_max_sim[idx] {
                            cand_max_sim[idx] = s;
                        }
                    }
                }
            }
            selected.push(ranked[pick].clone());
        }
    }

    // Present recalled blocks in chronological true_pos order so superseded -> current reads naturally.
    selected.sort_by_key(|j| j.true_pos);
    for job in &mut selected {
        sanitize_rehydrate_unicode(&mut job.statement);
    }
    selected
}

/// Normalizes invisible PDF/HTML Unicode artifacts in recalled passages (`U+00A0`, `U+202F`,
/// `U+2007` non-breaking/figure spaces -> ASCII `' '`), strips zero-width marks (`U+200B`,
/// `U+FEFF`), and removes Unicode soft hyphens (`U+00AD`, rejoining soft-hyphen wraps like
/// `"capi\u{00AD} talist"` -> `"capitalist"`). Prevents BPE token bloat and silent KV cap
/// truncation on NBSP-heavy documents without disturbing chunking or embedding caches.
fn sanitize_rehydrate_unicode(stmt: &mut String) {
    if !stmt.contains(['\u{00A0}', '\u{00AD}', '\u{2007}', '\u{200B}', '\u{202F}', '\u{FEFF}']) {
        return;
    }
    let mut out = String::with_capacity(stmt.len());
    let mut chars = stmt.chars().peekable();
    let mut prev_alpha = false;
    while let Some(c) = chars.next() {
        match c {
            '\u{00A0}' | '\u{202F}' | '\u{2007}' => {
                out.push(' ');
                prev_alpha = false;
            }
            '\u{200B}' | '\u{FEFF}' => {}
            '\u{00AD}' => {
                if prev_alpha {
                    let mut probe = chars.clone();
                    match probe.next() {
                        Some(' ') | Some('\n') => {
                            if probe.peek().is_some_and(|n| n.is_alphabetic()) {
                                chars.next();
                            }
                        }
                        Some('\r') if probe.peek() == Some(&'\n') => {
                            probe.next();
                            if probe.peek().is_some_and(|n| n.is_alphabetic()) {
                                chars.next();
                                chars.next();
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {
                out.push(c);
                prev_alpha = c.is_alphabetic();
            }
        }
    }
    *stmt = out;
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

        // Insert zero-keyword-overlap needle ("Oaxaca" <-> "Mexico") with aligned vector.
        store.insert_with_embedding(
            RecordPayload {
                statement: "There was an engineer living in Oaxaca, named Clara.".into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words("There was an engineer living in Oaxaca, named Clara."),
            vec!["oaxaca".into(), "clara".into()],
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
            "Which character has been to Mexico?",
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
            "Which character has been to Mexico?",
            None,
            Some(&[0.0, 1.0, 0.0, 0.0]),
            4000,
            512,
            10,
            &cfg,
        )
        .unwrap();
        assert_eq!(hybrid.len(), 1);
        assert!(hybrid[0].statement.contains("Oaxaca"));
        assert!(hybrid[0].statement.contains("Clara"));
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
                statement: "Actually, Kenji lives next to the Rijksmuseum.".into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words("Actually, Kenji lives next to the Rijksmuseum."),
            vec!["kenji".into(), "rijksmuseum".into()],
            None,
            600,
            20,
            20,
            false,
            Some(&[0.98, 0.20, 0.0, 0.0]),
        );

        let hits = select_for_recall_hybrid(
            &mut store,
            "Which character has been to Amsterdam?",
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
                .any(|j| j.statement.contains("Rijksmuseum") && j.statement.contains("Kenji")),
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
        let needle = "Clara works near the Rijksmuseum gallery.";
        store.insert_with_embedding(
            RecordPayload {
                statement: needle.into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words(needle),
            vec!["clara".into(), "rijksmuseum".into()],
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
            "Which person visited Amsterdam?",
            None,
            Some(&[0.45, 0.35, 0.0, 0.82]),
            4000,
            512,
            5,
            &cfg,
        )
        .unwrap();
        assert!(
            hits.iter().any(|h| h.statement.contains("Rijksmuseum")),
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

    #[test]
    fn multi_query_rrf_damps_ungrounded_generic_subquery() {
        let mut store = OrbitalStore::new(1024 * 1024, 0, None).unwrap();
        // Doc 0 aligns weakly with a generic/off-topic sub-query (cos ~ 0.30);
        // Doc 1 aligns strongly with the grounded sub-query (cos ~ 0.95).
        let docs: [(&str, [f32; 4]); 2] = [
            ("generic boilerplate preamble", [0.30, 0.9539, 0.0, 0.0]),
            ("substantive evidence passage", [0.0, 0.0, 0.95, 0.3122]),
        ];
        for (i, (stmt, emb)) in docs.iter().enumerate() {
            store.insert_with_embedding(
                RecordPayload {
                    statement: (*stmt).to_string(),
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &[],
                Vec::new(),
                None,
                (i as u64) * 100,
                1,
                i as i32,
                false,
                Some(emb),
            );
        }

        // Caller gives higher nominal weight (1.0) to the ungrounded query q0 and lower weight (0.5)
        // to the grounded query q1. Grounding confidence gating must let q1 win rank #1.
        let q0 = [1.0_f32, 0.0, 0.0, 0.0]; // max cos = 0.30 (margin 0.08)
        let q1 = [0.0_f32, 0.0, 1.0, 0.0]; // max cos = 0.95 (margin 0.73)
        let cfg = NarmerConfig {
            recall_max_records: 1,
            ..NarmerConfig::default()
        };
        let picked = select_for_recall_multi_query(
            &mut store,
            "which statement is correct",
            None,
            &[(&q0, 1.0), (&q1, 0.5)],
            10_000,
            100,
            2,
            &cfg,
        )
        .unwrap();
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].statement, "substantive evidence passage");
    }

    #[test]
    fn rare_opaque_code_rescue_surfaces_disjoint_entity_ids() {
        assert!(is_opaque_code_token("q318428"));
        assert!(is_opaque_code_token("e02387"));
        assert!(is_opaque_code_token("eng-4821"));
        assert!(!is_opaque_code_token("19th"));
        assert!(!is_opaque_code_token("21st"));
        assert!(!is_opaque_code_token("2024"));
        assert!(!is_opaque_code_token("v1"));

        let mut store = OrbitalStore::new(1024 * 1024, 0, None).unwrap();
        // 40 generic film chunks aligned strongly with the dense query (cos ~ 0.92).
        for i in 0..40u64 {
            let stmt = format!("film record {i} publication date 2008 duration 110 minute");
            let words = extract_content_words(&stmt);
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt,
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &words,
                Vec::new(),
                None,
                i * 100,
                1,
                i as i32,
                false,
                Some(&[0.92, 0.3919, 0.0, 0.0, 0.0, 0.0]),
            );
        }
        // 4 disjoint target entities with lower dense similarity (dense encoder blind to opaque IDs).
        for (idx, sku) in ["INV10421", "INV20842", "INV30915", "INV40277"].iter().enumerate() {
            let stmt = format!("{sku} release year 2005 duration 85 minute");
            let words = extract_content_words(&stmt);
            let pos = (40 + idx as u64) * 100;
            let mut emb = [0.50_f32, 0.0, 0.0, 0.0, 0.0, 0.0];
            emb[2 + idx] = 0.866;
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt,
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &words,
                Vec::new(),
                None,
                pos,
                1,
                (40 + idx) as i32,
                false,
                Some(&emb),
            );
        }
        let q = [1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0];
        let cfg = NarmerConfig {
            recall_max_records: 4,
            recall_mmr_lambda: 0.85,
            ..NarmerConfig::default()
        };
        let picked = select_for_recall_multi_query(
            &mut store,
            "Which entry has smallest duration?\nINV10421\nINV20842\nINV30915\nINV40277",
            None,
            &[(&q, 1.0)],
            100_000,
            100,
            2,
            &cfg,
        )
        .unwrap();
        assert_eq!(picked.len(), 4);
        for sku in ["INV10421", "INV20842", "INV30915", "INV40277"] {
            assert!(
                picked.iter().any(|j| j.statement.contains(sku)),
                "expected disjoint rare opaque ID {sku} to be recalled"
            );
        }
    }

    #[test]
    fn multi_clause_ungrounded_stem_lifts_starved_clause_without_spiking_top() {
        let mut store = OrbitalStore::new(1024 * 1024, 0, None).unwrap();
        // 30 chunks dominated by clause A ("din rail adapter mounting bracket"), high dense sim.
        for i in 0..30u64 {
            let stmt = format!("section {i} din rail adapter mounting bracket feeder installation");
            let words = extract_content_words(&stmt);
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt,
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &words,
                Vec::new(),
                None,
                i * 100,
                1,
                i as i32,
                false,
                Some(&[0.92, 0.3919, 0.0, 0.0]),
            );
        }
        // 1 starved clause-D chunk ("diagnostic indicator fault threshold reset"), low dense sim.
        let starved_stmt =
            "contactor opens diagnostic indicator fault threshold reset error message";
        let starved_words = extract_content_words(starved_stmt);
        store.insert_with_embedding(
            RecordPayload {
                statement: starved_stmt.to_string(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &starved_words,
            Vec::new(),
            None,
            3000,
            1,
            30,
            false,
            Some(&[0.35, 0.0, 0.9367, 0.0]),
        );

        let q_ungrounded = [0.0_f32, 0.0, 0.0, 1.0]; // generic stem, cos = 0.0
        let q_combined = [1.0_f32, 0.0, 0.0, 0.0]; // dominated by din rail adapter
        let cfg = NarmerConfig {
            recall_max_records: 4,
            recall_mmr_lambda: 0.85,
            ..NarmerConfig::default()
        };
        let multi_q = "Which statement is incorrect?\n\
            Mount the din rail adapter bracket on the feeder assembly.\n\
            Lock the feeder installation bracket onto the rail adapter.\n\
            When the contactor opens check diagnostic indicator fault threshold reset error message.";
        let picked = select_for_recall_multi_query(
            &mut store,
            multi_q,
            None,
            &[(&q_ungrounded, 1.0), (&q_combined, 0.5)],
            100_000,
            100,
            2,
            &cfg,
        )
        .unwrap();
        assert!(
            picked.iter().any(|j| j.statement.contains("diagnostic indicator")),
            "expected starved clause representative to be lifted into packed recall set"
        );
    }

    #[test]
    fn zero_spike_rare_short_label_lift_surfaces_starved_code_exemplars() {
        let mut store = OrbitalStore::new(1024 * 1024, 0, None).unwrap();
        // 50 topical concert-tour distractors with realistic decaying dense similarity.
        for i in 0..50u64 {
            let stmt = format!(
                "[Dialogue #{i}] Document: World concert tour itinerary rock band arena show {i}"
            );
            let words = extract_content_words(&stmt);
            let c0 = (0.94_f32 - (i as f32) * 0.008).max(0.55);
            let c1 = (1.0 - c0 * c0).sqrt();
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt,
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &words,
                Vec::new(),
                None,
                i * 100,
                1,
                i as i32,
                false,
                Some(&[c0, c1, 0.0, 0.0, 0.0, 0.0]),
            );
        }
        // 3 rare short-label demonstration turns on distinct unrelated topics (low dense sim).
        let ex_embs = [
            [0.25_f32, 0.0, 0.9682, 0.0, 0.0, 0.0],
            [0.25_f32, 0.0, 0.0, 0.9682, 0.0, 0.0],
            [0.25_f32, 0.0, 0.0, 0.0, 0.9682, 0.0],
        ];
        for (idx, code) in ["adx", "adm", "abv"].iter().enumerate() {
            let stmt = format!(
                "[Dialogue #{}] Historical treaty archive event label {code} Assistant: C",
                60 + idx
            );
            let words = extract_content_words(&stmt);
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt,
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &words,
                Vec::new(),
                None,
                (60 + idx as u64) * 100,
                1,
                60 + idx as i32,
                false,
                Some(&ex_embs[idx]),
            );
        }

        let q_emb = [1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0];
        let cfg = NarmerConfig {
            recalled_cap: 1024,
            recall_max_records: 8,
            recall_mmr_lambda: 0.85,
            recall_mmr_min_gain: 0.47,
            ..NarmerConfig::default()
        };
        let query = "Document: Croatian singer concert tour opening night album.\nA: adx\nB: adm\nC: abv";
        let picked = select_for_recall_multi_query(
            &mut store,
            query,
            None,
            &[(&q_emb, 1.0)],
            100_000,
            100,
            2,
            &cfg,
        )
        .unwrap();
        for code in ["adx", "adm", "abv"] {
            assert!(
                picked.iter().any(|j| j.statement.contains(code)),
                "expected rare short-label exemplar `{code}` to be lifted; got picked={:?}",
                picked.iter().map(|j| (j.record_id, j.score, &j.statement)).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn foreign_key_bridge_survives_hybrid_mmr_min_gain() {
        let mut store = OrbitalStore::new(1024 * 1024, 0, None).unwrap();
        // 30 background distractors.
        for i in 0..30u64 {
            let stmt = format!("Background encyclopedia article entry number {i} about literature");
            let words = extract_content_words(&stmt);
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt,
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &words,
                Vec::new(),
                None,
                i * 100,
                1,
                i as i32,
                false,
                Some(&[0.50, 0.866, 0.0, 0.0]),
            );
        }
        // Hop 1 seed: mentions queried entity Q181659 and points to foreign key Q994412.
        let hop1 = "[JSON entities > Q181659] received award Q994412 in 1995";
        let hop1_words = extract_content_words(hop1);
        store.insert_with_embedding(
            RecordPayload {
                statement: hop1.to_string(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &hop1_words,
            vec!["q181659".into(), "q994412".into()],
            None,
            4000,
            1,
            40,
            false,
            Some(&[0.92, 0.3919, 0.0, 0.0]),
        );
        // Hop 2 target: defines Q994412 inception date (low direct dense sim to query!).
        let hop2 = "[JSON entities > Q994412] Grand Master Award inception year 1975";
        let hop2_words = extract_content_words(hop2);
        store.insert_with_embedding(
            RecordPayload {
                statement: hop2.to_string(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &hop2_words,
            vec!["q994412".into()],
            None,
            5000,
            1,
            50,
            false,
            Some(&[0.15, 0.0, 0.9887, 0.0]),
        );

        let q = [1.0_f32, 0.0, 0.0, 0.0];
        let cfg = NarmerConfig {
            recalled_cap: 2560,
            recall_max_records: 8,
            recall_mmr_lambda: 0.85,
            recall_mmr_min_gain: 0.47,
            ..NarmerConfig::default()
        };
        let picked = select_for_recall_multi_query(
            &mut store,
            "What is the inception year of the award received by Q181659 in 1995?",
            None,
            &[(&q, 1.0)],
            100_000,
            100,
            2,
            &cfg,
        )
        .unwrap();
        assert!(
            picked.iter().any(|j| j.statement.contains("Q994412") && j.statement.contains("1975")),
            "expected 2-hop opaque foreign-key target Q994412 to survive hybrid MMR min_gain: {:?}",
            picked.iter().map(|j| (&j.statement, j.score)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn uppercase_hyphenated_code_rescue_surfaces_iso_and_protocol_codes() {
        assert!(is_uppercase_hyphen_code("IE-CE"));
        assert!(is_uppercase_hyphen_code("US-CA"));
        assert!(is_uppercase_hyphen_code("UTF-8"));
        assert!(is_uppercase_hyphen_code("FIN-WAIT-1"));
        assert!(!is_uppercase_hyphen_code("well-known"));
        assert!(!is_uppercase_hyphen_code("Non-Stop"));
        assert!(!is_uppercase_hyphen_code("----"));

        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        for i in 0..40u64 {
            let stmt = format!("Regional administrative division {i} overview and county notes.");
            let words = extract_content_words(&stmt);
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt,
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &words,
                Vec::new(),
                None,
                (i + 1) * 100,
                1,
                i as i32,
                false,
                Some(&[0.95, 0.3122, 0.0, 0.0]),
            );
        }
        let target = "County Clare has ISO 3166-2 code IE-CE in regional registry.";
        let target_words = extract_content_words(target);
        store.insert_with_embedding(
            RecordPayload {
                statement: target.to_string(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &target_words,
            Vec::new(),
            None,
            4000,
            1,
            40,
            false,
            Some(&[0.20, 0.0, 0.9798, 0.0]),
        );

        let q = [1.0_f32, 0.0, 0.0, 0.0];
        let cfg = NarmerConfig {
            recalled_cap: 1024,
            recall_max_records: 4,
            ..NarmerConfig::default()
        };
        let picked = select_for_recall_multi_query(
            &mut store,
            "Which county has ISO 3166-2 code IE-CE?",
            None,
            &[(&q, 1.0)],
            100_000,
            100,
            2,
            &cfg,
        )
        .unwrap();
        assert!(
            picked.iter().any(|j| j.statement.contains("IE-CE")),
            "expected rare ALL-CAPS hyphenated code IE-CE to be rescued: {:?}",
            picked.iter().map(|j| &j.statement).collect::<Vec<_>>()
        );
    }

    #[test]
    fn rare_comma_tuple_label_lift_surfaces_multi_label_glossaries() {
        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        for i in 0..48u64 {
            let stmt = format!("General bilingual sentence pair number {i} discussing trade.");
            let words = extract_content_words(&stmt);
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt,
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &words,
                Vec::new(),
                None,
                (i + 1) * 100,
                1,
                i as i32,
                false,
                Some(&[0.96, 0.28, 0.0, 0.0]),
            );
        }
        for (idx, (tok, gloss, emb)) in [
            ("kexlum", "diligent thrift", [0.25_f32, 0.0, 0.968, 0.0]),
            ("zenmar", "banking institution", [0.25_f32, 0.0, 0.0, 0.968]),
        ]
        .iter()
        .enumerate()
        {
            let stmt = format!("Glossary entry: {tok} translates to {gloss}.");
            let words = extract_content_words(&stmt);
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt,
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &words,
                Vec::new(),
                None,
                6000 + (idx as u64) * 100,
                1,
                60 + idx as i32,
                false,
                Some(emb),
            );
        }

        let q = [1.0_f32, 0.0, 0.0, 0.0];
        let cfg = NarmerConfig {
            recalled_cap: 2560,
            recall_max_records: 8,
            recall_mmr_lambda: 0.85,
            recall_mmr_min_gain: 0.47,
            ..NarmerConfig::default()
        };
        let query = "Translate the target terms:\nkexlum, zenmar\nkexlum, vorpal\ntorven, zenmar\ntorven, vorpal";
        let picked = select_for_recall_multi_query(
            &mut store,
            query,
            None,
            &[(&q, 1.0)],
            100_000,
            100,
            2,
            &cfg,
        )
        .unwrap();
        assert!(
            picked.iter().any(|j| j.statement.contains("kexlum")),
            "expected rare comma-tuple label kexlum to be surfaced: {:?}",
            picked.iter().map(|j| &j.statement).collect::<Vec<_>>()
        );
        assert!(
            picked.iter().any(|j| j.statement.contains("zenmar")),
            "expected rare comma-tuple label zenmar to be surfaced: {:?}",
            picked.iter().map(|j| &j.statement).collect::<Vec<_>>()
        );
    }

    #[test]
    fn conjunctive_opaque_code_join_ranks_dual_code_match_above_single_code_distractor() {
        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        // 65 background chunks; 10 of them (~15%) mention moderate-df code Q145 (country).
        for i in 0..65u64 {
            let stmt = if i < 10 {
                format!("General archive entry {i} originating in Q145.")
            } else {
                format!("General archive entry {i} with unrelated metadata.")
            };
            let words = extract_content_words(&stmt);
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt,
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &words,
                Vec::new(),
                None,
                (i + 1) * 100,
                1,
                i as i32,
                false,
                Some(&[0.5, 0.866, 0.0, 0.0]),
            );
        }
        // Single-code distractor: matches rare Q2736 with slightly higher dense sim, but NOT Q145.
        let single = "Sports documentary featuring Q2736 filmed in Canada.";
        store.insert_with_embedding(
            RecordPayload {
                statement: single.to_string(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words(single),
            Vec::new(),
            None,
            6000,
            1,
            60,
            false,
            Some(&[0.85, 0.5268, 0.0, 0.0]),
        );
        // Conjunctive target: matches BOTH rare Q2736 AND moderate-df Q145.
        let conj = "Television drama depicting Q2736 produced in Q145.";
        store.insert_with_embedding(
            RecordPayload {
                statement: conj.to_string(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words(conj),
            Vec::new(),
            None,
            6100,
            1,
            61,
            false,
            Some(&[0.70, 0.0, 0.7141, 0.0]),
        );

        let q = [1.0_f32, 0.0, 0.0, 0.0];
        let cfg = NarmerConfig {
            recalled_cap: 512,
            recall_max_records: 2,
            ..NarmerConfig::default()
        };
        let (ranked, _) = select_candidates_for_rerank(
            &mut store,
            "Which films depict Q2736 and originate in Q145?",
            None,
            &[(&q, 1.0)],
            100_000,
            100,
            2,
            &cfg,
            16,
        )
        .unwrap();
        assert!(
            ranked
                .first()
                .is_some_and(|j| j.statement.contains("Q2736") && j.statement.contains("Q145")),
            "expected conjunctive Q2736+Q145 hit at Rank #1, got: {:?}",
            ranked.iter().take(3).map(|j| (&j.statement, j.score)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn rare_opaque_code_survives_lexical_pool_cap_truncation_on_large_corpora() {
        let mut store = OrbitalStore::new(4 * 1024 * 1024, 16 * 1024 * 1024, None).unwrap();
        // 220 verbose distractors (> pool_cap=192) matching many prose query terms repeatedly,
        // plus 200 neutral filler chunks so the prose query terms still have non-trivial IDF.
        for i in 0..220u64 {
            let stmt = format!(
                "Regional county licence plate registry directory note {i} with licence plate county registry."
            );
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt.clone(),
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &extract_content_words(&stmt),
                Vec::new(),
                None,
                (i + 1) * 100,
                1,
                i as i32,
                false,
                Some(&[0.95, 0.3122, 0.0, 0.0]),
            );
        }
        for i in 220..420u64 {
            let stmt = format!("Unrelated archive document number {i} discussing astronomy.");
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt.clone(),
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &extract_content_words(&stmt),
                Vec::new(),
                None,
                (i + 1) * 100,
                1,
                i as i32,
                false,
                Some(&[0.10, 0.995, 0.0, 0.0]),
            );
        }
        // Terse JSON record matching ONLY the rare opaque code Q999888 (falls past rank 192 in raw BM25!).
        let needle = "{\"id\":\"Q999888\",\"name\":\"Clare\"}";
        store.insert_with_embedding(
            RecordPayload {
                statement: needle.to_string(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words(needle),
            Vec::new(),
            None,
            50_000,
            1,
            500,
            false,
            Some(&[0.10, 0.0, 0.995, 0.0]),
        );

        let q = [1.0_f32, 0.0, 0.0, 0.0];
        let cfg = NarmerConfig {
            recalled_cap: 1024,
            recall_max_records: 4,
            ..NarmerConfig::default()
        };
        let picked = select_for_recall_multi_query(
            &mut store,
            "Which regional county licence plate registry directory matches Q999888?",
            None,
            &[(&q, 1.0)],
            100_000,
            100,
            2,
            &cfg,
        )
        .unwrap();
        assert!(
            picked.iter().any(|j| j.statement.contains("Q999888")),
            "expected terse rare-code record Q999888 to survive pool_cap=192 BM25 truncation: {:?}",
            picked.iter().map(|j| &j.statement).collect::<Vec<_>>()
        );
    }

    #[test]
    fn pack_reranked_jobs_deduplicates_verbatim_subsumed_chunks_and_reclaims_budget() {
        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        let part_a = "Step 3.2: Enter the audio folder path and run audio slicing with default parameters. ".repeat(4);
        let full_ab = format!(
            "{part_a}\nAfter slicing completes, check the output/slicer_opt directory for cut files."
        );
        let step_c = "Step 3.3: Run voice noise reduction on output/slicer_opt for low-clarity audio.";

        let id_a = store.insert_with_embedding(
            RecordPayload {
                statement: part_a.clone(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words(&part_a),
            Vec::new(),
            None,
            100,
            1,
            1,
            false,
            Some(&[1.0, 0.0, 0.0, 0.0]),
        );
        let id_ab = store.insert_with_embedding(
            RecordPayload {
                statement: full_ab.clone(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words(&full_ab),
            Vec::new(),
            None,
            200,
            1,
            2,
            false,
            Some(&[0.95, 0.3122, 0.0, 0.0]),
        );
        let id_c = store.insert_with_embedding(
            RecordPayload {
                statement: step_c.to_string(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words(step_c),
            Vec::new(),
            None,
            300,
            1,
            3,
            false,
            Some(&[0.0, 1.0, 0.0, 0.0]),
        );

        let jobs = vec![
            RehydrateJob {
                record_id: id_a,
                prev_span: String::new(),
                statement: part_a,
                true_pos: 100,
                timestamp_day: 1,
                role: RecordRole::Document,
                score: 15.0,
                is_retired: false,
            },
            RehydrateJob {
                record_id: id_ab,
                prev_span: String::new(),
                statement: full_ab,
                true_pos: 200,
                timestamp_day: 2,
                role: RecordRole::Document,
                score: 13.0,
                is_retired: false,
            },
            RehydrateJob {
                record_id: id_c,
                prev_span: String::new(),
                statement: step_c.to_string(),
                true_pos: 300,
                timestamp_day: 3,
                role: RecordRole::Document,
                score: 10.0,
                is_retired: false,
            },
        ];

        // Budget fits `full_ab` (~156t) + `step_c` (~43t) = ~199t, but would NOT fit `part_a` + `full_ab` + `step_c` (~324t).
        let cfg = NarmerConfig {
            recalled_cap: 230,
            recall_max_records: 4,
            recall_mmr_lambda: 0.85,
            ..NarmerConfig::default()
        };
        let packed = pack_reranked_jobs(&store, jobs, true, &cfg);
        assert_eq!(packed.len(), 2, "expected part_a upgraded to full_ab + step_c: {packed:?}");
        assert!(packed.iter().any(|j| j.record_id == id_ab));
        assert!(packed.iter().any(|j| j.record_id == id_c));
        assert!(!packed.iter().any(|j| j.record_id == id_a));
    }

    #[test]
    fn enumerated_checklist_clauses_lift_starved_items_even_when_primary_query_is_grounded() {
        assert!(is_enumerated_clause_line("(1) First verification claim"));
        assert!(is_enumerated_clause_line("2. Second verification claim"));
        assert!(is_enumerated_clause_line("- Bullet verification claim"));
        assert!(!is_enumerated_clause_line("Plain prose sentence line"));

        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        for i in 0..28u64 {
            let stmt = format!(
                "Carbon trading pilot project {i} in Beijing and Shanghai launched in 2011."
            );
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt.clone(),
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &extract_content_words(&stmt),
                Vec::new(),
                None,
                (i + 1) * 100,
                1,
                i as i32,
                false,
                Some(&[0.95, 0.3122, 0.0, 0.0]),
            );
        }
        // Starved item (3): matches clause (3) lexically with high precision, but has lower dense sim.
        let target = "Ambient particulate mortality reached 852000 premature deaths in 2017.";
        store.insert_with_embedding(
            RecordPayload {
                statement: target.to_string(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words(target),
            Vec::new(),
            None,
            4000,
            1,
            40,
            false,
            Some(&[0.25, 0.0, 0.968, 0.0]),
        );

        let q0 = [1.0_f32, 0.0, 0.0, 0.0];
        let q1 = [0.98_f32, 0.199, 0.0, 0.0];
        let cfg = NarmerConfig {
            recalled_cap: 2560,
            recall_max_records: 8,
            recall_mmr_lambda: 0.85,
            recall_mmr_min_gain: 0.47,
            ..NarmerConfig::default()
        };
        let query = "Verify which statements are false:\n\
            (1) Carbon trading pilot projects in Beijing and Shanghai launched in 2011.\n\
            (2) Municipal subsidy grants expanded across coastal provinces in 2014.\n\
            (3) Ambient particulate mortality reached 852000 premature deaths in 2017.";
        let picked = select_for_recall_multi_query(
            &mut store,
            query,
            None,
            &[(&q0, 1.0), (&q1, 0.5)],
            100_000,
            100,
            2,
            &cfg,
        )
        .unwrap();
        assert!(
            picked.iter().any(|j| j.statement.contains("852000")),
            "expected enumerated checklist item (3) to be lifted despite grounded q0: {:?}",
            picked.iter().map(|j| &j.statement).collect::<Vec<_>>()
        );
    }

    #[test]
    fn embedded_table_continuation_chunks_lift_alongside_top_table_hit() {
        assert_eq!(
            embedded_table_breadcrumb_key("[Table 1. Demographics | Cols: Group A Group B]\nRow 1")
                .as_deref(),
            Some("table 1")
        );
        assert_eq!(
            embedded_table_key("Table 1. Demographic survey results\nAge\nSex").as_deref(),
            Some("table 1")
        );
        assert_eq!(
            embedded_table_breadcrumb_key("[Table Columns: ID, Name, Salary]\n1, Alice, 100"),
            None
        );

        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        let hdr = "[Table 1. Demographic survey results | Cols: Category Cohort A Cohort B]";
        // Opening chunk carries raw `Table 1.` caption without synthetic `[Table ...]` wrapper.
        let chunk_top = "Table 1. Demographic survey results\nAge\nSex\nResidence\n120 (45.0)\n140 (55.0)".to_string();
        let chunk_cont = format!("{hdr}\nAnnual income\n<1000\n516 (32.2)\n>=3500\n373 (23.3)");
        let id_top = store.insert_with_embedding(
            RecordPayload {
                statement: chunk_top.clone(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words(&chunk_top),
            Vec::new(),
            None,
            1000,
            1,
            10,
            false,
            Some(&[0.98, 0.199, 0.0, 0.0]),
        );
        let id_cont = store.insert_with_embedding(
            RecordPayload {
                statement: chunk_cont.clone(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words(&chunk_cont),
            Vec::new(),
            None,
            2000,
            1,
            11,
            false,
            Some(&[0.35, 0.9367, 0.0, 0.0]),
        );
        // Add prose distractors that score between top and numeric continuation chunk.
        for i in 0..8u64 {
            let prose = format!(
                "Discussion section {i} analyzing demographic survey results and methodology."
            );
            store.insert_with_embedding(
                RecordPayload {
                    statement: prose.clone(),
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &extract_content_words(&prose),
                Vec::new(),
                None,
                5000 + i * 500,
                1,
                20 + i as i32,
                false,
                Some(&[0.80, 0.0, 0.60, 0.0]),
            );
        }

        let q = [1.0_f32, 0.0, 0.0, 0.0];
        let cfg = NarmerConfig {
            recalled_cap: 2560,
            recall_max_records: 8,
            recall_mmr_lambda: 0.85,
            recall_mmr_min_gain: 0.47,
            ..NarmerConfig::default()
        };
        let picked = select_for_recall_multi_query(
            &mut store,
            "From Table 1 demographic survey results, what is the income distribution?",
            None,
            &[(&q, 1.0)],
            100_000,
            100,
            2,
            &cfg,
        )
        .unwrap();
        assert!(picked.iter().any(|j| j.record_id == id_top));
        assert!(
            picked.iter().any(|j| j.record_id == id_cont),
            "expected immediate Table 1 continuation chunk to be lifted: {:?}",
            picked.iter().map(|j| j.record_id).collect::<Vec<_>>()
        );
    }

    #[test]
    fn starved_entity_coverage_lift_rescues_rare_comparative_entity_without_spiking_top() {
        let mut store = OrbitalStore::new(2 * 1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        let mut dominant_ids = Vec::new();
        // 12 dominant-entity chunks that align closely with the query vector.
        for i in 0..12 {
            let s = format!("AlphaSuite evaluation sample {i} measures calibration drift.");
            let mut emb = vec![0.0_f32; 8];
            emb[0] = 0.95;
            emb[1 + (i % 6)] = 0.25;
            let id = store.insert_with_embedding(
                RecordPayload {
                    statement: s.clone(),
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &extract_content_words(&s),
                Vec::new(),
                None,
                (i * 100) as u64,
                1,
                1,
                false,
                Some(&emb),
            );
            dominant_ids.push(id);
        }
        // 32 unrelated background chunks so corpus size >= 40 and KESTREL is rare (df/N <= 0.08).
        for i in 0..32 {
            let s = format!("Background methodology paragraph {i} on statistical sampling.");
            let mut emb = vec![0.0_f32; 8];
            emb[7] = 1.0;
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
                (2000 + i * 100) as u64,
                1,
                1,
                false,
                Some(&emb),
            );
        }
        // 1 rare starved-entity chunk (`KESTREL`) with lower dense alignment than the 12 AlphaSuite chunks.
        let rare_stmt = "KESTREL includes binary and multi-label anomaly annotations.";
        let rare_emb = [0.25_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.96];
        let rare_id = store.insert_with_embedding(
            RecordPayload {
                statement: rare_stmt.into(),
                turn_text: String::new(),
                prev_span: String::new(),
                key_sig: Vec::new(),
            },
            &extract_content_words(rare_stmt),
            Vec::new(),
            None,
            9000,
            1,
            1,
            false,
            Some(&rare_emb),
        );

        let q = [1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let cfg = NarmerConfig {
            recall_max_records: 6,
            recalled_cap: 1024,
            recall_min_semantic_cosine: 0.1,
            ..NarmerConfig::default()
        };
        let picked = select_for_recall_multi_query(
            &mut store,
            "Compare AlphaSuite and KESTREL: does KESTREL use anomaly labels while AlphaSuite tests calibration?",
            None,
            &[(&q, 1.0)],
            100_000,
            100,
            2,
            &cfg,
        )
        .unwrap();
        assert!(
            picked.iter().any(|j| j.record_id == rare_id),
            "expected starved comparative entity KESTREL to be surfaced: {:?}",
            picked.iter().map(|j| j.record_id).collect::<Vec<_>>()
        );
        // Zero-spike invariant: top-ranked hit must remain a dominant AlphaSuite chunk, not KESTREL.
        let top_score_job = picked.iter().max_by(|a, b| a.score.total_cmp(&b.score)).unwrap();
        assert!(
            dominant_ids.contains(&top_score_job.record_id),
            "starved-entity lift must never spike above primary rank-1 hit"
        );
    }

    #[test]
    fn high_relevance_rank1_adjacent_neighbor_survives_topical_mmr_competition() {
        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        // 30 chunks: chunk 10 is Rank #1, chunk 9 is its direct boundary neighbor defining the
        // problem setup (high topical similarity with Rank #1 & chunk 15), and chunks 15..19
        // are topical competitors. Lifting chunk 9 to 0.90 * r1_score keeps it in top-3.
        for i in 0..30u64 {
            let (stmt, emb) = match i {
                9 => (
                    "Problem formulation: three dataset partitions aligned labeled, aligned unlabeled, and unaligned unlabeled.",
                    [0.86_f32, 0.5103, 0.0, 0.0],
                ),
                10 => (
                    "Method pretraining leverages all aligned unlabeled and unaligned unlabeled partitions jointly.",
                    [0.99_f32, 0.1411, 0.0, 0.0],
                ),
                15 => (
                    "Baseline uses aligned unlabeled samples across parties during training.",
                    [0.75_f32, 0.6614, 0.0, 0.0],
                ),
                20 => (
                    "Evaluation benchmarks latency and throughput across four public datasets.",
                    [0.72_f32, 0.0, 0.6940, 0.0],
                ),
                _ => (
                    "General background discussion on distributed optimization schedules.",
                    [0.10_f32, 0.0, 0.0, 0.9950],
                ),
            };
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt.into(),
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &extract_content_words(stmt),
                Vec::new(),
                None,
                (i + 1) * 100,
                i + 1,
                (i + 1) as i32,
                false,
                Some(&emb),
            );
        }
        let cfg = NarmerConfig {
            recall_max_records: 3,
            recalled_cap: 1024,
            recall_mmr_lambda: 0.85,
            ..NarmerConfig::default()
        };
        let picked = select_for_recall_hybrid(
            &mut store,
            "Which dataset partitions are introduced and used during pretraining?",
            None,
            Some(&[0.98, 0.199, 0.0, 0.0]),
            10_000,
            512,
            50,
            &cfg,
        )
        .unwrap();
        assert!(
            picked.iter().any(|j| j.record_id == 9),
            "expected high-relevance Rank-1 neighbor chunk 9 to survive MMR: {:?}",
            picked.iter().map(|j| j.record_id).collect::<Vec<_>>()
        );
    }

    #[test]
    fn pack_reranked_jobs_sanitizes_nbsp_zero_width_and_soft_hyphen_wraps() {
        let store = OrbitalStore::new(1024 * 1024, 0, None).unwrap();
        let jobs = vec![RehydrateJob {
            record_id: 0,
            prev_span: String::new(),
            statement: "The\u{00A0}scope\u{00A0}of\u{200B} capi\u{00AD} talist acknowl\u{00AD}\nedged +12.5\u{202F}%\u{FEFF}".into(),
            true_pos: 100,
            timestamp_day: 1,
            role: RecordRole::User,
            score: 10.0,
            is_retired: false,
        }];
        let picked = pack_reranked_jobs(&store, jobs, false, &NarmerConfig::default());
        assert_eq!(picked.len(), 1);
        assert_eq!(
            picked[0].statement,
            "The scope of capitalist acknowledged +12.5 %"
        );
    }

    #[test]
    fn inline_enumerated_clause_splitter_and_assistant_label_matcher() {
        let line = "Verify: (1) Alpha paper reports 25bps effect (2) Beta paper studies housing (3) Gamma paper tests spreads";
        let segs = split_inline_enumerated_clauses(line).expect("should split 3 inline clauses");
        assert_eq!(segs.len(), 3);
        assert!(segs[0].starts_with("(1) Alpha"));
        assert!(segs[1].starts_with("(2) Beta"));
        assert!(segs[2].starts_with("(3) Gamma"));
        assert!(split_inline_enumerated_clauses("Only (1) one and (2) two items").is_none());

        let dlg = "[Dialogue #4]\nOptions: (A) aan\n(B) abb\nAssistant: B (abb)";
        assert!(has_assistant_answer_label(dlg, "abb"));
        assert!(!has_assistant_answer_label(dlg, "aan"));
    }

    #[test]
    fn exact_opaque_code_survives_overlapping_chunk_pos_overshoot() {
        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        let mut target_id = 0u64;
        let mut live_tail_id = 0u64;
        for i in 0..40u64 {
            // 1.25x overlap inflation over a 10,000-token document: positions span [100 .. 12500].
            let pos = 100 + i * 318;
            let stmt = if i == 35 {
                "Entity record Q1161659 links to Q2736 and originates in Q145."
            } else if i == 39 {
                "Trailing live-window entry referencing Q1161659 inside recent window."
            } else {
                "Ordinary background entry describing unrelated historical archives."
            };
            let id = store.insert_with_embedding(
                RecordPayload {
                    statement: stmt.into(),
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &extract_content_words(stmt),
                Vec::new(),
                None,
                pos,
                1,
                1,
                false,
                None,
            );
            if i == 35 {
                target_id = id;
            }
            if i == 39 {
                live_tail_id = id;
            }
        }
        let cfg = NarmerConfig {
            recall_max_records: 4,
            recalled_cap: 512,
            ..NarmerConfig::default()
        };
        let picked = select_for_recall(
            &mut store,
            "Which entry links Q1161659 to Q2736 and Q145?",
            None,
            10_000,
            512,
            2,
            &cfg,
        )
        .unwrap();
        assert!(
            picked.iter().any(|j| j.record_id == target_id),
            "rare opaque code at 88% of document must not be blacked out by overlap overshoot"
        );
        assert!(
            !picked.iter().any(|j| j.record_id == live_tail_id),
            "trailing chunk genuinely inside live_recent_span must remain excluded"
        );
    }

    #[test]
    fn assess_recall_confidence_gates_on_oov_and_dense_similarity() {
        let mut store = OrbitalStore::new(1024 * 1024, 4 * 1024 * 1024, None).unwrap();
        for i in 0..30u64 {
            let (stmt, emb) = if i == 5 {
                (
                    "The geothermal turbine reached forty megawatts during winter operations."
                        .to_string(),
                    [0.95_f32, 0.3122, 0.0, 0.0],
                )
            } else {
                (
                    format!("Routine station inspection record {i} logged nominal pressure."),
                    [0.10_f32, 0.0, 0.995, 0.0],
                )
            };
            store.insert_with_embedding(
                RecordPayload {
                    statement: stmt.clone(),
                    turn_text: String::new(),
                    prev_span: String::new(),
                    key_sig: Vec::new(),
                },
                &extract_content_words(&stmt),
                Vec::new(),
                None,
                (i + 1) * 100,
                1,
                1,
                false,
                Some(&emb),
            );
        }

        // OOV query with weak dense similarity (< 0.55) -> needs expansion.
        let weak_q = [0.30_f32, 0.0, 0.30, 0.9055];
        let weak = assess_recall_confidence(
            &store,
            "Which facility uses basalt heat exchangers?",
            &[(&weak_q, 1.0)],
            10_000,
        );
        assert!(weak.oov_stem_terms >= 1);
        assert!(weak.peak_dense_cos < 0.55);
        assert!(weak.needs_query_expansion);

        // OOV query but strong dense similarity (>= 0.55) -> no expansion needed.
        let strong_q = [0.96_f32, 0.28, 0.0, 0.0];
        let strong_dense = assess_recall_confidence(
            &store,
            "Which facility uses basalt heat exchangers?",
            &[(&strong_q, 1.0)],
            10_000,
        );
        assert!(strong_dense.peak_dense_cos >= 0.55);
        assert!(!strong_dense.needs_query_expansion);

        // Grounded query with zero OOV terms -> never expands even with weak embedding.
        let grounded = assess_recall_confidence(
            &store,
            "Which geothermal turbine reached forty megawatts during winter operations?",
            &[(&weak_q, 1.0)],
            10_000,
        );
        assert_eq!(grounded.oov_stem_terms, 0);
        assert!(!grounded.needs_query_expansion);

        // Query with >= 2 rare lexical anchors matched -> suppresses expansion even with OOV + weak dense.
        let multi_rare = assess_recall_confidence(
            &store,
            "Which geothermal turbine uses basalt heat exchangers?",
            &[(&weak_q, 1.0)],
            10_000,
        );
        assert!(multi_rare.oov_stem_terms >= 1);
        assert!(multi_rare.rare_matched_stem_terms >= 2);
        assert!(!multi_rare.needs_query_expansion);
    }
}
