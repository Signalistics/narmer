//! Statement segmentation, surprisal write gates, entity/update extraction, and follow-up detection.

use std::collections::HashSet;

use crate::config::NarmerConfig;

/// A candidate statement extracted from a user turn or document chunk.
#[derive(Clone, Debug)]
pub struct StatementUnit {
    /// Clean statement text.
    pub text: String,
    /// Immediately preceding text span for contextual KV rehydration.
    pub prev_span: String,
    /// Byte offset inside the source message.
    pub byte_start: usize,
    /// Byte end inside the source message.
    pub byte_end: usize,
    /// Extracted content words (lowercased, stopword-filtered).
    pub content_words: Vec<String>,
    /// Extracted entities / variable names / identifiers for graph linking.
    pub entities: Vec<String>,
    /// Optional normalized subject key for update/supersede chain tracking.
    pub subject_key: Option<String>,
    /// True if statement carries explicit factual cues (numbers, dates, codes, assignments).
    pub has_factual_cue: bool,
}

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "here", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "more", "my", "no", "not",
    "now", "of", "on", "one", "or", "our", "out", "she", "so", "some", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "to", "too", "up", "us", "very",
    "was", "we", "were", "what", "when", "where", "which", "who", "why", "will", "with", "would",
    "you", "your",
];

/// Splits a message into statement units while preserving each unit's preceding context span.
pub fn split_statements(text: &str, prev_span_max_chars: usize) -> Vec<StatementUnit> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        let is_break = b == b'\n'
            || ((b == b'.' || b == b'!' || b == b'?')
                && (i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace())
                && !is_decimal_dot(bytes, i));
        if is_break {
            let end = if b == b'\n' { i } else { i + 1 };
            push_trimmed_span(text, start, end, &mut spans);
            start = i + 1;
        }
        i += 1;
    }
    push_trimmed_span(text, start, bytes.len(), &mut spans);

    let mut units = Vec::with_capacity(spans.len());
    for &(s, e) in &spans {
        let stmt = text[s..e].trim();
        if stmt.len() < 4 {
            continue;
        }
        let prev_span = slice_preceding_chars(text, s, prev_span_max_chars);
        let content_words = extract_content_words(stmt);
        let (entities, subject_key, has_factual_cue) = extract_entities_and_cues(stmt);
        units.push(StatementUnit {
            text: stmt.to_string(),
            prev_span,
            byte_start: s,
            byte_end: e,
            content_words,
            entities,
            subject_key,
            has_factual_cue,
        });
    }
    units
}

fn is_decimal_dot(bytes: &[u8], i: usize) -> bool {
    i > 0
        && i + 1 < bytes.len()
        && bytes[i] == b'.'
        && bytes[i - 1].is_ascii_digit()
        && bytes[i + 1].is_ascii_digit()
}

fn push_trimmed_span(text: &str, mut s: usize, mut e: usize, out: &mut Vec<(usize, usize)>) {
    let bytes = text.as_bytes();
    while s < e && bytes[s].is_ascii_whitespace() {
        s += 1;
    }
    while e > s && bytes[e - 1].is_ascii_whitespace() {
        e -= 1;
    }
    if e > s {
        out.push((s, e));
    }
}

fn slice_preceding_chars(text: &str, byte_pos: usize, max_chars: usize) -> String {
    if byte_pos == 0 || max_chars == 0 {
        return String::new();
    }
    let prefix = &text[..byte_pos];
    let char_count = prefix.chars().count();
    if char_count <= max_chars {
        return prefix.trim().to_string();
    }
    let skip = char_count - max_chars;
    let start_byte = prefix
        .char_indices()
        .nth(skip)
        .map(|(b, _)| b)
        .unwrap_or(0);
    prefix[start_byte..].trim().to_string()
}

/// Extracts normalized content words (preserving identifiers, numbers, and hyphen/underscore tokens).
pub fn extract_content_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let trimmed = raw.trim_matches(|c: char| c == '_' || c == '-');
        if trimmed.len() < 2 {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if STOPWORDS.binary_search(&lower.as_str()).is_ok() {
            continue;
        }
        out.push(lower);
    }
    out
}

/// Extracts entity links (proper nouns, variable assignments, codes/identifiers),
/// an optional normalized update subject key, and whether factual cues are present.
pub(crate) fn extract_entities_and_cues(stmt: &str) -> (Vec<String>, Option<String>, bool) {
    let mut entities = Vec::new();
    let mut seen = HashSet::new();
    let mut has_factual_cue = false;

    // Detect variable assignments such as `VAR X = Y`, `X = 12345`, `X is assigned Y`.
    if stmt.contains('=') || stmt.contains("->") || stmt.to_ascii_lowercase().contains("assigned") {
        has_factual_cue = true;
    }

    let tokens: Vec<&str> = stmt.split_whitespace().collect();
    for (idx, raw) in tokens.iter().enumerate() {
        let clean = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '$');
        if clean.is_empty() {
            continue;
        }
        let has_digit = clean.chars().any(|c| c.is_ascii_digit());
        let has_upper = clean.chars().any(|c| c.is_ascii_uppercase());
        let has_sym = clean.contains('$') || clean.contains('_') || clean.contains('-');
        let all_upper = clean.len() >= 2 && clean.chars().all(|c| !c.is_ascii_lowercase()) && has_upper;

        if has_digit || clean.starts_with('$') {
            has_factual_cue = true;
        }

        // Proper nouns (mid-sentence capitalized), ALL-CAPS vars/codes, or alphanumeric identifiers.
        let is_entity = all_upper
            || (has_upper && has_digit)
            || (has_sym && clean.len() >= 3)
            || (idx > 0
                && clean.len() >= 2
                && clean.chars().next().is_some_and(|c| c.is_ascii_uppercase()));

        if is_entity {
            let norm = clean.trim_start_matches('$').to_ascii_lowercase();
            if norm.len() >= 2 && STOPWORDS.binary_search(&norm.as_str()).is_err() && seen.insert(norm.clone()) {
                entities.push(norm);
            }
        }
    }

    // Build a normalized subject key for update/supersede linking:
    // 1. If there is a `:` or `=` delimiter, take the normalized left-hand content words.
    // 2. Otherwise combine the top 2 content nouns/entities when factual cues are present.
    let subject_key = if let Some((lhs, _)) = stmt.split_once('=').or_else(|| stmt.split_once(':')) {
        let lhs_words = extract_content_words(lhs);
        if !lhs_words.is_empty() && lhs_words.len() <= 5 {
            Some(lhs_words.join(" "))
        } else {
            None
        }
    } else if has_factual_cue {
        let words = extract_content_words(stmt);
        let key_words: Vec<&str> = words
            .iter()
            .filter(|w| !w.chars().all(|c| c.is_ascii_digit()))
            .take(3)
            .map(String::as_str)
            .collect();
        if key_words.len() >= 2 {
            Some(key_words.join(" "))
        } else {
            None
        }
    } else {
        None
    };

    (entities, subject_key, has_factual_cue)
}

/// Evaluates the orbital write gate for a statement unit given optional model token surprisals (`-ln p`).
pub fn passes_write_gate(
    unit: &StatementUnit,
    token_surprisals: Option<&[f32]>,
    cfg: &NarmerConfig,
) -> bool {
    if unit.content_words.is_empty() {
        return false;
    }
    if let Some(nlls) = token_surprisals
        && !nlls.is_empty()
    {
        let mut sum = 0.0_f32;
        let mut peak = 0.0_f32;
        for &v in nlls {
            let x = v.max(0.0);
            sum += x;
            if x > peak {
                peak = x;
            }
        }
        let mean = sum / nlls.len() as f32;
        if mean >= cfg.surprisal_mean_threshold || peak >= cfg.surprisal_peak_threshold {
            return true;
        }
    }
    // Always preserve statements with explicit factual/variable/identifier cues.
    unit.has_factual_cue || !unit.entities.is_empty()
}

/// Detects short conversational follow-ups that do not need orbital recall (§3.4).
pub fn is_followup_only(query: &str) -> bool {
    let lower = query.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return true;
    }
    // Explicit reminder or temporal recall cues always trigger recall.
    for cue in [
        "remind", "remember", "earlier", "before", "last ", "previous", "what was", "what did",
        "who ", "when ", "where ", "how much", "cost", "quote", "number", "code", "date",
    ] {
        if lower.contains(cue) {
            return false;
        }
    }
    let words = extract_content_words(&lower);
    if words.is_empty() {
        return true;
    }
    if words.len() <= 2 {
        let generic = [
            "continue", "more", "explain", "elaborate", "details", "example", "examples",
            "thanks", "thank", "okay", "sure", "yes", "yeah", "nope", "great", "cool",
            "interesting", "summary", "summarize", "history",
        ];
        if words.iter().all(|w| generic.contains(&w.as_str())) {
            return true;
        }
    }
    false
}

/// Splits a long single-message document into `(body, tail_question)` (§3.5).
/// Returns `None` if the message is short enough to process as an ordinary turn.
pub fn split_long_document(text: &str, min_tokens: usize) -> Option<(&str, &str)> {
    // Fast word-count approximation (~1.3 tokens/word).
    let approx_tokens = text.split_whitespace().count() * 4 / 3;
    if approx_tokens < min_tokens {
        return None;
    }
    // Find the final paragraph or question block near the end of the message (last ~2000 chars).
    let tail_search_start = text.len().saturating_sub(2048);
    let tail_search_start = text.ceil_char_boundary(tail_search_start);
    let suffix = &text[tail_search_start..];
    if let Some(rel_idx) = suffix.rfind("\n\n") {
        let split_at = tail_search_start + rel_idx + 2;
        let body = text[..split_at].trim_end();
        let tail = text[split_at..].trim_start();
        if !body.is_empty() && !tail.is_empty() {
            return Some((body, tail));
        }
    }
    if let Some(rel_idx) = suffix.rfind('\n') {
        let split_at = tail_search_start + rel_idx + 1;
        let body = text[..split_at].trim_end();
        let tail = text[split_at..].trim_start();
        if !body.is_empty() && !tail.is_empty() {
            return Some((body, tail));
        }
    }
    None
}
