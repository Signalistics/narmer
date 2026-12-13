//! Orbital recall selection: IDF/BM25 rarity, multi-hop entity & variable-chain expansion,
//! update/history awareness, and optional model-native key-signature reranking (§3.4).

use std::collections::{HashMap, HashSet};
use std::io;

use crate::codebook::dot_slice;
use crate::config::NarmerConfig;
use crate::orbital::gate::{extract_content_words, is_followup_only};
use crate::orbital::store::OrbitalStore;

/// One selected record packaged for engine-side contextual KV rehydration.
#[derive(Clone, Debug)]
pub struct RehydrateJob {
    pub record_id: u64,
    pub prev_span: String,
    pub statement: String,
    pub true_pos: u64,
    pub timestamp_day: i32,
    pub score: f32,
    pub is_retired: bool,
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
    if store.is_empty() || is_followup_only(query_text) {
        return Ok(Vec::new());
    }

    let query_words = extract_content_words(query_text);
    if query_words.is_empty() {
        return Ok(Vec::new());
    }

    let lower_q = query_text.to_ascii_lowercase();
    let asks_history = lower_q.contains("originally")
        || lower_q.contains("previous")
        || lower_q.contains("before")
        || lower_q.contains("first ")
        || lower_q.contains("old ")
        || lower_q.contains("last year")
        || lower_q.contains("used to");
    let asks_frequency = lower_q.contains("most frequent")
        || lower_q.contains("common word")
        || lower_q.contains("frequent word");

    let n_docs = store.len().max(1) as f32;
    let window_floor = true_len.saturating_sub(live_recent_span);

    // Stage 1: IDF-weighted lexical matching (skipping records still in the live window/bridge).
    let mut scores: HashMap<u64, f32> = HashMap::new();
    let mut matched_terms: HashMap<u64, usize> = HashMap::new();

    for word in &query_words {
        let Some(postings) = store.inverted_postings(word) else {
            continue;
        };
        let df = postings.len() as f32;
        let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.1);
        for &(rec_id, tf) in postings {
            let Some(meta) = store.meta(rec_id) else {
                continue;
            };
            if meta.true_pos >= window_floor && !meta.is_summary {
                continue;
            }
            let tf_sat = (f32::from(tf) * 2.2) / (f32::from(tf) + 1.2);
            *scores.entry(rec_id).or_insert(0.0) += idf * tf_sat;
            *matched_terms.entry(rec_id).or_insert(0) += 1;
        }
    }

    // Include frequency summary records directly on whole-document aggregation queries (§3.5).
    if asks_frequency {
        for meta in store.metas() {
            if meta.is_summary {
                *scores.entry(meta.id).or_insert(0.0) += 12.0;
            }
        }
    }

    if scores.is_empty() {
        return Ok(Vec::new());
    }

    // Stage 2: Multi-hop link expansion (entity links + variable chains + supersede chains).
    let mut frontier: Vec<(u64, f32)> = scores.iter().map(|(&id, &s)| (id, s)).collect();
    frontier.sort_by(|a, b| b.1.total_cmp(&a.1));
    frontier.truncate(cfg.recall_max_records.max(8) * 2);

    let mut visited: HashSet<u64> = frontier.iter().map(|&(id, _)| id).collect();
    for hop in 1..=cfg.recall_max_hops {
        let decay = 0.68_f32.powi(hop as i32);
        let mut next_frontier = Vec::new();
        for &(seed_id, seed_score) in &frontier {
            let Some(meta) = store.meta(seed_id).cloned() else {
                continue;
            };

            // Follow update / supersede links in both directions.
            for linked_opt in [meta.supersedes, meta.superseded_by] {
                if let Some(linked_id) = linked_opt
                    && let Some(lm) = store.meta(linked_id)
                    && (lm.true_pos < window_floor || lm.is_summary)
                {
                    let boost = seed_score * 0.85 * decay;
                    *scores.entry(linked_id).or_insert(0.0) += boost;
                    if visited.insert(linked_id) {
                        next_frontier.push((linked_id, boost));
                    }
                }
            }

            // Follow shared entities (solves multi-hop variable tracking and HotpotQA bridges).
            for ent in &meta.entities {
                if let Some(neighbors) = store.entity_records(ent) {
                    // Cap fanout on very common entities.
                    let fanout_scale = 1.0 / (1.0 + (neighbors.len() as f32).ln());
                    for &nbr_id in neighbors.iter().take(16) {
                        if nbr_id == seed_id {
                            continue;
                        }
                        let Some(nm) = store.meta(nbr_id) else {
                            continue;
                        };
                        if nm.true_pos >= window_floor && !nm.is_summary {
                            continue;
                        }
                        let boost = seed_score * 0.55 * decay * fanout_scale;
                        *scores.entry(nbr_id).or_insert(0.0) += boost;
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

    // Stage 3: Fault candidate payloads in from disk BEFORE final reranking (§3.3).
    let mut candidates: Vec<(u64, f32)> = scores.into_iter().collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    candidates.truncate((cfg.recall_max_records * 4).max(32));

    for &(id, _) in &candidates {
        store.ensure_loaded(id, current_turn)?;
    }

    // Stage 4: Rerank with model-native key signature dot product, update priority, and recency.
    let mut ranked: Vec<RehydrateJob> = Vec::with_capacity(candidates.len());
    for (id, base_score) in candidates {
        let Some(rec) = store.get_loaded(id) else {
            continue;
        };
        let mut final_score = base_score;

        // Multi-term coverage bonus.
        let coverage = matched_terms.get(&id).copied().unwrap_or(0) as f32;
        final_score += 0.35 * coverage;

        // Current vs retired update bonus.
        let is_retired = rec.meta.superseded_by.is_some();
        if is_retired {
            if asks_history {
                final_score *= 1.15;
            } else {
                // Keep retired copy reachable when relevant, but prefer the current update.
                final_score *= 0.72;
            }
        } else if rec.meta.supersedes.is_some() && !asks_history {
            final_score *= 1.25;
        }

        // Mild recency tie-breaker across turns.
        let turn_frac = if current_turn > 0 {
            (rec.meta.turn_id as f32 / current_turn as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        final_score += 0.15 * turn_frac;

        // Model-native pre-RoPE key signature similarity (no external embedder).
        if let Some(q_sig) = query_key_sig
            && !rec.payload.key_sig.is_empty()
            && rec.payload.key_sig.len() == q_sig.len()
        {
            let sim = dot_slice(q_sig, &rec.payload.key_sig).clamp(-1.0, 1.0);
            final_score += 1.5 * sim.max(0.0);
        }

        ranked.push(RehydrateJob {
            record_id: id,
            prev_span: rec.payload.prev_span.clone(),
            statement: rec.payload.statement.clone(),
            true_pos: rec.meta.true_pos,
            timestamp_day: rec.meta.timestamp_day,
            score: final_score,
            is_retired,
        });
    }

    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.true_pos.cmp(&a.true_pos))
    });

    // Stage 5: Pack up to `recall_max_records` and `recalled_cap` estimated tokens.
    let mut selected = Vec::new();
    let mut est_tokens = 0usize;
    for job in ranked {
        if selected.len() >= cfg.recall_max_records {
            break;
        }
        let job_tokens = (job.statement.split_whitespace().count() * 4 / 3).max(4);
        if est_tokens + job_tokens > cfg.recalled_cap && !selected.is_empty() {
            continue;
        }
        est_tokens += job_tokens;
        selected.push(job);
    }

    // Present recalled blocks in chronological true_pos order so superseded -> current reads naturally.
    selected.sort_by_key(|j| j.true_pos);
    Ok(selected)
}
