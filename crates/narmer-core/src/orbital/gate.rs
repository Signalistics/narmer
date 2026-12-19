//! Statement segmentation, surprisal write gates, entity/update extraction, and follow-up detection.

use std::borrow::Cow;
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

#[inline]
fn is_stopword(s: &str) -> bool {
    if s.len() > 5 {
        return false;
    }
    matches!(
        s,
        "a" | "an" | "and" | "are" | "as" | "at" | "be" | "been" | "being" | "but" | "by"
            | "can" | "could" | "did" | "do" | "does" | "for" | "from" | "had" | "has"
            | "have" | "he" | "her" | "here" | "him" | "his" | "how" | "i" | "if" | "in"
            | "into" | "is" | "it" | "its" | "just" | "me" | "more" | "my" | "no" | "not"
            | "now" | "of" | "on" | "one" | "or" | "our" | "out" | "she" | "so" | "some"
            | "than" | "that" | "the" | "their" | "them" | "then" | "there" | "these"
            | "they" | "this" | "to" | "too" | "up" | "us" | "very" | "was" | "we" | "were"
            | "what" | "when" | "where" | "which" | "who" | "why" | "will" | "with"
            | "would" | "you" | "your"
    )
}

/// Common abbreviations that end with `.` and should not trigger a sentence break.
const ABBREVIATIONS: &[&str] = &[
    "dr", "e.g", "eg", "etc", "fig", "i.e", "ie", "inc", "jr", "ltd", "mr", "mrs", "ms", "no",
    "prof", "sr", "st", "vs",
];

/// Temporal/conversational lead-in words excluded from heuristic subject keys so unrelated
/// statements sharing a casual prefix do not falsely supersede one another.
const SUBJECT_LEAD_STOP: &[&str] = &[
    "actually", "also", "always", "checked", "currently", "earlier", "finally", "however",
    "later", "maybe", "mentioned", "never", "note", "noted", "please", "really", "recently",
    "remember", "routine", "said", "still", "today", "told", "tomorrow", "update", "updated",
    "yesterday",
];

/// Splits a message into statement units while preserving each unit's preceding context span.
///
/// Fenced code blocks (` ``` ... ``` `) are kept intact as atomic units, and common abbreviations
/// (`e.g.`, `Dr.`, `vs.`) and decimal numbers (`3.14`) do not prematurely terminate sentences.
pub fn split_statements(text: &str, prev_span_max_chars: usize) -> Vec<StatementUnit> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut in_fence = false;

    while i < bytes.len() {
        // Detect fenced code block delimiters (``` at start of line, optionally indented).
        if (i == 0 || bytes[i - 1] == b'\n') && is_fence_line(bytes, i) {
            let line_end = find_line_end(bytes, i);
            if !in_fence {
                push_trimmed_span(text, start, i, &mut spans);
                start = i;
                in_fence = true;
            } else {
                push_trimmed_span(text, start, line_end, &mut spans);
                start = if line_end < bytes.len() && bytes[line_end] == b'\n' {
                    line_end + 1
                } else {
                    line_end
                };
                in_fence = false;
            }
            i = if line_end < bytes.len() && bytes[line_end] == b'\n' {
                line_end + 1
            } else {
                line_end
            };
            continue;
        }

        if in_fence {
            i += 1;
            continue;
        }

        let b = bytes[i];
        // Handle unspaced CJK sentence terminators (`。`, `！`, `？`, each 3 UTF-8 bytes).
        if b >= 0xE0
            && let Some(ch) = text[i..].chars().next()
            && matches!(ch, '。' | '！' | '？')
        {
            let next_i = i + ch.len_utf8();
            push_trimmed_span(text, start, next_i, &mut spans);
            start = next_i;
            i = next_i;
            continue;
        }
        let is_break = b == b'\n'
            || ((b == b'.' || b == b'!' || b == b'?')
                && (i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace())
                && !is_decimal_dot(bytes, i)
                && !(b == b'.' && is_abbreviation_dot(text, i)));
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

fn is_fence_line(bytes: &[u8], line_start: usize) -> bool {
    let mut k = line_start;
    while k < bytes.len() && (bytes[k] == b' ' || bytes[k] == b'\t') {
        k += 1;
    }
    k + 2 < bytes.len() && bytes[k] == b'`' && bytes[k + 1] == b'`' && bytes[k + 2] == b'`'
}

fn find_line_end(bytes: &[u8], mut k: usize) -> usize {
    while k < bytes.len() && bytes[k] != b'\n' {
        k += 1;
    }
    k
}

fn is_abbreviation_dot(text: &str, dot_idx: usize) -> bool {
    let bytes = text.as_bytes();
    if dot_idx == 0 {
        return false;
    }
    let mut start = dot_idx;
    while start > 0
        && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'.')
    {
        start -= 1;
    }
    let tok = text[start..dot_idx].trim_matches('.').to_ascii_lowercase();
    if tok.is_empty() {
        return false;
    }
    if tok.len() == 1 && tok.as_bytes()[0].is_ascii_alphabetic() {
        return true;
    }
    ABBREVIATIONS.binary_search(&tok.as_str()).is_ok()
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

#[inline]
fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xAC00..=0xD7AF
            | 0xF900..=0xFAFF
    )
}

#[inline]
fn needs_lexical_normalization(c: char) -> bool {
    matches!(
        c,
        '\u{00AD}'
            | '\u{200B}'..='\u{200D}'
            | '\u{FEFF}'
            | '\u{2010}'..='\u{2012}'
            | '\u{2212}'
            | '\u{FF0D}'
            | '\u{FB00}'..='\u{FB06}'
            | '\u{FF10}'..='\u{FF19}'
            | '\u{FF21}'..='\u{FF3A}'
            | '\u{FF41}'..='\u{FF5A}'
    )
}

/// Normalizes PDF typographic ligatures, soft hyphens (including soft-hyphenated line wraps),
/// zero-width characters, Unicode intra-word hyphens, and fullwidth ASCII alphanumerics for
/// lexical tokenization without modifying stored document text or chunk boundaries.
pub(crate) fn normalize_lexical_text(text: &str) -> Cow<'_, str> {
    if text.is_ascii() || !text.chars().any(needs_lexical_normalization) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\u{00AD}' => {
                // Rejoin PDF soft-hyphen wraps like `capi\u{00AD} talist` or `acknowl\u{00AD}\nedged`.
                let mut skipped_ws = false;
                while let Some(&next) = chars.peek() {
                    if matches!(next, ' ' | '\t' | '\r' | '\n') {
                        chars.next();
                        skipped_ws = true;
                    } else {
                        break;
                    }
                }
                if skipped_ws
                    && let Some(&next) = chars.peek()
                    && !next.is_lowercase()
                {
                    out.push(' ');
                }
            }
            '\u{200B}'..='\u{200D}' | '\u{FEFF}' => {}
            '\u{2010}'..='\u{2012}' | '\u{2212}' | '\u{FF0D}' => out.push('-'),
            '\u{FB00}' => out.push_str("ff"),
            '\u{FB01}' => out.push_str("fi"),
            '\u{FB02}' => out.push_str("fl"),
            '\u{FB03}' => out.push_str("ffi"),
            '\u{FB04}' => out.push_str("ffl"),
            '\u{FB05}' | '\u{FB06}' => out.push_str("st"),
            '\u{FF10}'..='\u{FF19}' => out.push((b'0' + (c as u32 - 0xFF10) as u8) as char),
            '\u{FF21}'..='\u{FF3A}' => out.push((b'A' + (c as u32 - 0xFF21) as u8) as char),
            '\u{FF41}'..='\u{FF5A}' => out.push((b'a' + (c as u32 - 0xFF41) as u8) as char),
            _ => out.push(c),
        }
    }
    Cow::Owned(out)
}

/// Streams normalized content words to `f` without per-word heap allocations on the ASCII fast path.
pub(crate) fn for_each_content_word(text: &str, mut f: impl FnMut(&str)) {
    if text.is_ascii() {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        let mut buf = [0u8; 64];
        let mut long_buf = String::new();
        while i < len {
            while i < len
                && !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
            {
                i += 1;
            }
            let start = i;
            while i < len
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
            {
                i += 1;
            }
            let mut s = start;
            let mut e = i;
            while s < e && (bytes[s] == b'_' || bytes[s] == b'-') {
                s += 1;
            }
            while e > s && (bytes[e - 1] == b'_' || bytes[e - 1] == b'-') {
                e -= 1;
            }
            let wlen = e - s;
            if wlen < 2 {
                continue;
            }
            if wlen <= buf.len() {
                for (k, &b) in bytes[s..e].iter().enumerate() {
                    buf[k] = b.to_ascii_lowercase();
                }
                // SAFETY: all bytes are ASCII lowercase.
                let word = unsafe { std::str::from_utf8_unchecked(&buf[..wlen]) };
                if !is_stopword(word) {
                    f(word);
                }
            } else {
                long_buf.clear();
                for &b in &bytes[s..e] {
                    long_buf.push(b.to_ascii_lowercase() as char);
                }
                f(long_buf.as_str());
            }
        }
        return;
    }
    let norm = normalize_lexical_text(text);
    let mut scratch = String::with_capacity(32);
    let mut non_cjk = String::new();
    let mut cjk_run: Vec<char> = Vec::new();
    let mut bg = String::with_capacity(8);
    for raw in norm.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let trimmed = raw.trim_matches(|c: char| c == '_' || c == '-');
        if trimmed.len() < 2 {
            continue;
        }
        if !trimmed.is_ascii() && trimmed.chars().any(is_cjk_char) {
            non_cjk.clear();
            cjk_run.clear();
            let emit_non_cjk =
                |buf: &mut String, scratch: &mut String, cb: &mut dyn FnMut(&str)| {
                    let t = buf.trim_matches(|c: char| c == '_' || c == '-');
                    if t.len() >= 2 {
                        scratch.clear();
                        if t.is_ascii() {
                            for b in t.bytes() {
                                scratch.push(b.to_ascii_lowercase() as char);
                            }
                        } else {
                            for ch in t.chars() {
                                for lc in ch.to_lowercase() {
                                    scratch.push(lc);
                                }
                            }
                        }
                        if !is_stopword(scratch.as_str()) {
                            cb(scratch.as_str());
                        }
                    }
                    buf.clear();
                };
            let emit_cjk = |run: &mut Vec<char>, bg: &mut String, cb: &mut dyn FnMut(&str)| {
                if run.len() == 1 {
                    bg.clear();
                    bg.push(run[0]);
                    cb(bg.as_str());
                } else if run.len() >= 2 {
                    for w in run.windows(2) {
                        bg.clear();
                        bg.push(w[0]);
                        bg.push(w[1]);
                        cb(bg.as_str());
                    }
                }
                run.clear();
            };
            for ch in trimmed.chars() {
                if is_cjk_char(ch) {
                    if !non_cjk.is_empty() {
                        emit_non_cjk(&mut non_cjk, &mut scratch, &mut f);
                    }
                    cjk_run.push(ch);
                } else {
                    if !cjk_run.is_empty() {
                        emit_cjk(&mut cjk_run, &mut bg, &mut f);
                    }
                    non_cjk.push(ch);
                }
            }
            if !non_cjk.is_empty() {
                emit_non_cjk(&mut non_cjk, &mut scratch, &mut f);
            }
            if !cjk_run.is_empty() {
                emit_cjk(&mut cjk_run, &mut bg, &mut f);
            }
            continue;
        }
        scratch.clear();
        if trimmed.is_ascii() {
            for b in trimmed.bytes() {
                scratch.push(b.to_ascii_lowercase() as char);
            }
        } else {
            for ch in trimmed.chars() {
                for lc in ch.to_lowercase() {
                    scratch.push(lc);
                }
            }
        }
        if is_stopword(scratch.as_str()) {
            continue;
        }
        f(scratch.as_str());
    }
}

/// Extracts normalized content words (preserving identifiers, numbers, and hyphen/underscore tokens),
/// folding PDF ligatures/soft hyphens/Unicode dashes and emitting overlapping character bigrams
/// for unsegmented CJK (Chinese/Japanese/Korean) runs.
pub fn extract_content_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for_each_content_word(text, |w| out.push(w.to_string()));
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
            if norm.len() >= 2 && !is_stopword(&norm) && seen.insert(norm.clone()) {
                entities.push(norm);
            }
        }
    }

    // Build a normalized subject key for update/supersede linking:
    // 1. Strip any leading synthetic breadcrumb line (`[Table Columns: ...]`, `[Context: ...]`,
    //    `[JSON ...]`) so shared chunk headers never collide on a single `subject_key` and falsely
    //    mark earlier passages of a document as `SUPERSEDED`.
    // 2. Fenced code blocks never auto-supersede conversational facts.
    // 3. If there is a `:` or `=` delimiter (outside code), take the normalized left-hand words.
    // 4. Otherwise require salient domain/entity words (skipping temporal/conversational lead-ins)
    //    so unrelated sentences sharing a casual prefix do not falsely retire one another.
    let body_for_key = if stmt.starts_with('[')
        && let Some((first_line, rest)) = stmt.split_once('\n')
        && first_line.trim_end().ends_with(']')
    {
        rest.trim_start()
    } else {
        stmt
    };
    let is_json_breadcrumb = stmt.starts_with("[JSON ");
    let is_dialogue_breadcrumb = stmt.starts_with("[Dialogue ");
    let is_file_breadcrumb = stmt.starts_with("[File: ");
    let is_code_block = body_for_key.starts_with("```");
    let subject_key = if is_code_block || is_dialogue_breadcrumb || is_file_breadcrumb {
        None
    } else if let Some((lhs, _)) = body_for_key
        .split_once('=')
        .or_else(|| body_for_key.split_once(':'))
    {
        // Ignore JSON syntax prefixes (`{"key":`, `"value":`, `{}, "relation":`) inside
        // minified-JSON chunks so unrelated records never form false SUPERSEDED chains.
        if is_json_breadcrumb && lhs.contains(['{', '}', '[', ']', '"']) {
            None
        } else {
            let lhs_words = extract_content_words(lhs);
            if !lhs_words.is_empty() && lhs_words.len() <= 5 {
                Some(lhs_words.join(" "))
            } else {
                None
            }
        }
    } else if has_factual_cue {
        let words = extract_content_words(body_for_key);
        let mut key_words: Vec<&str> = Vec::with_capacity(3);
        for w in &words {
            if w.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            if SUBJECT_LEAD_STOP.binary_search(&w.as_str()).is_ok() {
                continue;
            }
            if !key_words.contains(&w.as_str()) {
                key_words.push(w.as_str());
            }
            if key_words.len() == 3 {
                break;
            }
        }
        if key_words.len() >= 2 && (!entities.is_empty() || key_words.len() >= 3) {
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
            "ahead", "continue", "cool", "details", "elaborate", "example", "examples", "explain",
            "go", "great", "history", "interesting", "more", "nope", "ok", "okay", "please",
            "proceed", "summarize", "summary", "sure", "tell", "thank", "thanks", "yeah", "yes",
        ];
        if words.iter().all(|w| generic.contains(&w.as_str())) {
            return true;
        }
    }
    false
}

/// Returns `true` when `query` looks like a referential/anaphoric or low-cue follow-up question
/// that benefits from blending high-IDF terms from the previous 1–2 user turns.
pub fn needs_context_enrichment(query: &str) -> bool {
    let lower = query.trim().to_ascii_lowercase();
    if lower.is_empty() || is_followup_only(&lower) {
        return false;
    }
    let padded = format!(" {lower} ");
    for cue in [
        " that ", " those ", " it ", " them ", " instead", " compare ", " earlier", " previous",
        " other one", " second one", " first one", " same ", " above", " before", " what about",
        " how about", " why did ", " which one",
    ] {
        if padded.contains(cue) {
            return true;
        }
    }
    let words = extract_content_words(&lower);
    lower.ends_with('?') && words.len() <= 3
}

/// Splits a long single-message document into `(body, tail_question)` (§3.5).
/// Returns `None` if the message is short enough to process as an ordinary turn.
pub fn split_long_document(text: &str, min_tokens: usize) -> Option<(&str, &str)> {
    // Byte/word upper-bound estimate so unspaced CJK text and minified JSON trigger cleanly.
    let approx_tokens = text
        .len()
        .div_ceil(3)
        .max(text.split_whitespace().count() * 4 / 3);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_breadcrumb_prefix_does_not_collide_subject_key() {
        let (_, k_tbl_1, _) = extract_entities_and_cues(
            "[Table Columns: EEID Full Name Department Salary]\nE001 Alice Engineering 150000",
        );
        let (_, k_tbl_2, _) = extract_entities_and_cues(
            "[Table Columns: EEID Full Name Department Salary]\nE002 Bob Finance 120000",
        );
        assert_ne!(k_tbl_1.as_deref(), Some("table columns"));
        assert_ne!(k_tbl_1, k_tbl_2);

        let (_, k_ctx_1, _) = extract_entities_and_cues(
            "[Context: class Scheduler > def allocate]\nfn allocate_block(node) returns primary",
        );
        let (_, k_ctx_2, _) = extract_entities_and_cues(
            "[Context: class Scheduler > def rebalance]\nfn rebalance_ring(cluster) migrates shards",
        );
        assert_ne!(k_ctx_1.as_deref(), Some("context"));
        assert_ne!(k_ctx_2.as_deref(), Some("context"));

        let (_, k_json, _) = extract_entities_and_cues(
            "[JSON run_id=sim_v1, node_count=10 | section: node_0]\n\"reading\": [10, 0, 9]",
        );
        assert_ne!(k_json.as_deref(), Some("json run_id"));
        assert!(k_json.is_none());

        let (_, k_json_attr, _) = extract_entities_and_cues(
            "[JSON entities > SKU40921 (Horizon)]\n[{\"key\": \"duration\", \"value\": 85}]",
        );
        assert!(k_json_attr.is_none());
    }

    #[test]
    fn cjk_character_bigrams_enable_lexical_matching_without_affecting_ascii() {
        let zh = extract_content_words("大力推进商业银行金融服务");
        assert!(zh.contains(&"银行".to_string()), "expected 银行 bigram: {zh:?}");
        assert!(zh.contains(&"金融".to_string()), "expected 金融 bigram: {zh:?}");

        let mixed = extract_content_words("TCP关闭连接状态v2");
        assert!(mixed.contains(&"tcp".to_string()));
        assert!(mixed.contains(&"关闭".to_string()));
        assert!(mixed.contains(&"连接".to_string()));
        assert!(mixed.contains(&"v2".to_string()));

        // Plain ASCII/Latin tokens are untouched.
        let ascii = extract_content_words("COBALT-3928 user_id 2025");
        assert_eq!(ascii, vec!["cobalt-3928", "user_id", "2025"]);
    }

    #[test]
    fn pdf_ligatures_soft_hyphens_unicode_case_and_cjk_sentence_splits() {
        // PDF ligatures, soft-hyphenated wraps, non-breaking hyphens, fullwidth ASCII, Unicode case.
        let words = extract_content_words(
            "Conﬁdence in workﬂow oﬃce capi\u{00AD} talist COBALT\u{2011}3928 ＡＢＣ１２ Über Москва",
        );
        assert!(words.contains(&"confidence".to_string()), "{words:?}");
        assert!(words.contains(&"workflow".to_string()), "{words:?}");
        assert!(words.contains(&"office".to_string()), "{words:?}");
        assert!(words.contains(&"capitalist".to_string()), "{words:?}");
        assert!(words.contains(&"cobalt-3928".to_string()), "{words:?}");
        assert!(words.contains(&"abc12".to_string()), "{words:?}");
        assert!(words.contains(&"über".to_string()), "{words:?}");
        assert!(words.contains(&"москва".to_string()), "{words:?}");

        // Unspaced CJK sentence terminators split statements cleanly.
        let units = split_statements("第一句关于数据库配置。第二句关于缓存策略！第三句是否生效？", 32);
        assert_eq!(units.len(), 3, "expected 3 CJK statements: {units:?}");

        // Unspaced CJK / minified JSON triggers split_long_document cleanly.
        let cjk_doc = format!("{}\n\n关键问题是什么？", "这是一段很长的中文文档内容".repeat(40));
        assert!(split_long_document(&cjk_doc, 200).is_some());
    }
}
