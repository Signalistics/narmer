//! Zero-dependency structure-aware document chunking (with context breadcrumbs) and
//! deterministic tabular/JSON structured-data profiling for Tier-2 Orbital memory.
//!
//! - [`chunk_document_with_breadcrumbs`] splits long documents into newline- and
//!   indentation-preserving overlapping passages while prepending compact 1-line
//!   breadcrumbs (table column headers, code file/symbol headers, Markdown section
//!   titles, or JSON root metadata) so neither the embedder nor the LLM ever sees
//!   orphan rows or unframed code snippets. Plain running prose is untouched.
//! - [`profile_structured_document`] scans tabular files (CSV, TSV, pipe tables,
//!   fixed-width aligned tables) and structured JSON multi-record/multi-round logs
//!   in pure Rust `std` to emit an exact, compact summary record (`is_summary = true`)
//!   carrying row counts, numeric aggregates, group-by averages, and per-entity totals.

use std::collections::{BTreeMap, HashMap, HashSet};

/// Splits a long document into newline- and indentation-preserving overlapping chunks,
/// automatically prepending a compact 1-line structural breadcrumb when the document
/// contains table headers, code file/symbol markers, Markdown headings, or JSON metadata.
///
/// Plain running prose (with no structural framing) is returned without any synthetic prefix.
pub fn chunk_document_with_breadcrumbs(
    text: &str,
    max_chars: usize,
    overlap_chars: usize,
) -> Vec<String> {
    let max_chars = max_chars.max(64);
    let eff_overlap = overlap_chars.min(max_chars / 2);

    // Detect JSON conversation/demonstration arrays (`[{"role": "user", ...}, {"role": "assistant", ...}]`)
    // so long user turns stay paired with their trailing prompt and assistant response.
    if let Some(chat_chunks) = try_chunk_json_conversation_array(text, max_chars, eff_overlap) {
        return chat_chunks;
    }

    // Detect small/medium table headers (<=200 lines) and genuine Markdown documents (excluding
    // code repositories whose README preamble headings would otherwise leak onto source files).
    let lines_all: Vec<&str> = text.lines().collect();
    let table_header: Option<String> = if lines_all.len() <= 200 {
        detect_table_header_line(&lines_all)
    } else {
        None
    };
    let use_md_headings = table_header.is_none() && is_markdown_heading_doc(&lines_all);
    let use_code_files =
        table_header.is_none() && !use_md_headings && count_code_file_markers(&lines_all) >= 2;

    let mut out: Vec<String> = Vec::new();
    let mut cur_lines: Vec<String> = Vec::new();
    let mut cur_len = 0usize;

    // Rolling structural breadcrumbs tracked as we scan through the document.
    let mut active_section: Option<String> = None;
    let mut active_table: Option<String> = None;
    let mut active_file: Option<String> = None;
    let mut table_start_idx = 0usize;
    let mut table_prose_run = 0usize;
    let mut chunk_breadcrumb: Option<String> = None;

    let build_breadcrumb =
        |table_hdr: &Option<String>,
         active_tbl: &Option<String>,
         active_f: &Option<String>,
         sec: &Option<String>|
         -> Option<String> {
            if let Some(h) = table_hdr {
                return Some(format!("[Table Columns: {h}]"));
            }
            if let Some(t) = active_tbl {
                return Some(format!("[{t}]"));
            }
            if let Some(f) = active_f {
                return Some(format!("[File: {f}]"));
            }
            sec.as_ref().map(|s| format!("[Context: {s}]"))
        };

    let emit_chunk = |raw_body: String,
                      breadcrumb: &Option<String>,
                      chunk_idx: usize,
                      out: &mut Vec<String>| {
        if raw_body.trim().is_empty() {
            return;
        }
        if chunk_idx > 0
            && let Some(bc) = breadcrumb
            && !raw_body.starts_with(bc.as_str())
        {
            // Avoid duplicating an identical header line already at the top of the chunk.
            let first_line = raw_body.lines().next().unwrap_or("").trim();
            let already_has_hdr = bc
                .strip_prefix("[Table Columns: ")
                .and_then(|s| s.strip_suffix(']'))
                .is_some_and(|h| {
                    !h.is_empty()
                        && first_line.starts_with(&h[..h.floor_char_boundary(h.len().min(24))])
                })
                || bc
                    .strip_prefix("[File: ")
                    .and_then(|s| s.strip_suffix(']'))
                    .is_some_and(|f| !f.is_empty() && first_line.contains(f))
                || bc
                    .strip_prefix('[')
                    .and_then(|s| s.strip_suffix(']'))
                    .and_then(|s| s.split(" | Cols:").next())
                    .is_some_and(|cap| {
                        cap.len() >= 12
                            && raw_body.contains(&cap[..cap.floor_char_boundary(cap.len().min(32))])
                    });
            if !already_has_hdr {
                out.push(format!("{bc}\n{raw_body}"));
                return;
            }
        }
        out.push(raw_body);
    };

    let flush_with_overlap = |cur_lines: &mut Vec<String>,
                              cur_len: &mut usize,
                              breadcrumb: &Option<String>,
                              out: &mut Vec<String>| {
        if cur_lines.is_empty() {
            return;
        }
        let body = cur_lines.join("\n");
        let idx = out.len();
        emit_chunk(body, breadcrumb, idx, out);

        if eff_overlap == 0 {
            cur_lines.clear();
            *cur_len = 0;
            return;
        }
        let mut keep = Vec::new();
        let mut kept_len = 0usize;
        for l in cur_lines.iter().rev() {
            let add = l.len() + usize::from(!keep.is_empty());
            if kept_len + add > eff_overlap && !keep.is_empty() {
                break;
            }
            kept_len += add;
            keep.push(l.clone());
            if kept_len >= eff_overlap {
                break;
            }
        }
        keep.reverse();
        *cur_lines = keep;
        *cur_len = kept_len;
    };

    let mut blank_run = 0usize;
    let mut in_code_fence = false;
    for (line_idx, raw_line) in lines_all.iter().enumerate() {
        let line = raw_line.trim_end();
        let trimmed = line.trim();

        if trimmed.is_empty() {
            blank_run += 1;
            if blank_run == 1 && !cur_lines.is_empty() && cur_len >= max_chars * 2 / 3 {
                flush_with_overlap(&mut cur_lines, &mut cur_len, &chunk_breadcrumb, &mut out);
                chunk_breadcrumb =
                    build_breadcrumb(&table_header, &active_table, &active_file, &active_section);
            }
            continue;
        }
        blank_run = 0;

        if (use_md_headings || use_code_files)
            && (trimmed.starts_with("```") || trimmed.starts_with("~~~"))
        {
            in_code_fence = !in_code_fence;
        }

        // Track explicit file-path boundaries in multi-file code bundles (`diff --git`,
        // `<file path="...">`, `=== path/file.ext ===`, `File: path/file.ext`, `# path/file.ext`).
        if use_code_files
            && !in_code_fence
            && let Some(file_path) = detect_code_file_marker(line)
        {
            active_file = Some(file_path);
            if !cur_lines.is_empty() && cur_len >= max_chars / 2 {
                flush_with_overlap(&mut cur_lines, &mut cur_len, &chunk_breadcrumb, &mut out);
                chunk_breadcrumb =
                    build_breadcrumb(&table_header, &active_table, &active_file, &active_section);
            }
        }

        // Track embedded multi-line table captions (`Table 1. ...` / `Table 2: ...`) inside
        // long prose/PDF documents so continuation chunks keep their caption and column headers,
        // automatically clearing once normal prose resumes.
        if table_header.is_none() && !use_md_headings {
            if let Some(tbl_bc) = detect_embedded_table_breadcrumb(&lines_all, line_idx) {
                active_table = Some(tbl_bc);
                table_start_idx = line_idx;
                table_prose_run = 0;
            } else if active_table.is_some() && line_idx > table_start_idx {
                let digits = trimmed.bytes().filter(|b| b.is_ascii_digit()).count();
                let is_prose_line = trimmed.len() >= 55
                    && !trimmed.contains('\t')
                    && !trimmed.contains('|')
                    && digits * 10 <= trimmed.len();
                if is_prose_line {
                    table_prose_run += 1;
                    if table_prose_run >= 2 {
                        active_table = None;
                        table_prose_run = 0;
                    }
                } else {
                    table_prose_run = 0;
                }
            }
        }

        // Track unindented Markdown `## ` / `### ` headings in genuine Markdown documents
        // (ignoring `#` comments inside fenced code blocks).
        if use_md_headings
            && !in_code_fence
            && update_heading_marker(line, &mut active_section)
            && !cur_lines.is_empty()
            && cur_len >= max_chars / 2
        {
            flush_with_overlap(&mut cur_lines, &mut cur_len, &chunk_breadcrumb, &mut out);
            chunk_breadcrumb =
                build_breadcrumb(&table_header, &active_table, &active_file, &active_section);
        }

        if cur_lines.is_empty() {
            chunk_breadcrumb =
                build_breadcrumb(&table_header, &active_table, &active_file, &active_section);
        }

        // Reserve space for the breadcrumb line so total chunk size stays near `max_chars`.
        let bc_overhead = chunk_breadcrumb.as_ref().map_or(0, |b| b.len() + 1);
        let body_budget = max_chars.saturating_sub(bc_overhead).max(max_chars / 2);

        if line.len() > body_budget {
            if !cur_lines.is_empty() {
                flush_with_overlap(&mut cur_lines, &mut cur_len, &chunk_breadcrumb, &mut out);
                cur_lines.clear();
                cur_len = 0;
            }
            if is_minified_json_line(trimmed) {
                chunk_minified_json_line(line, max_chars, eff_overlap, &mut out);
                continue;
            }
            let cur_bc =
                build_breadcrumb(&table_header, &active_table, &active_file, &active_section);
            let mut start = 0usize;
            while start < line.len() {
                let mut end = (start + body_budget).min(line.len());
                while end < line.len() && !line.is_char_boundary(end) {
                    end -= 1;
                }
                if end < line.len()
                    && let Some(sp) = line[start..end].rfind(' ')
                    && sp > body_budget / 2
                {
                    end = start + sp;
                }
                if end <= start {
                    end = line.len();
                }
                let piece = line[start..end].trim().to_string();
                let idx = out.len();
                emit_chunk(piece, &cur_bc, idx, &mut out);
                if end >= line.len() {
                    break;
                }
                let mut next_start = end.saturating_sub(eff_overlap);
                while next_start < end && !line.is_char_boundary(next_start) {
                    next_start += 1;
                }
                start = if next_start > start { next_start } else { end };
            }
            continue;
        }

        let add = line.len() + usize::from(!cur_lines.is_empty());
        if !cur_lines.is_empty() && cur_len + add > body_budget {
            flush_with_overlap(&mut cur_lines, &mut cur_len, &chunk_breadcrumb, &mut out);
            chunk_breadcrumb =
                build_breadcrumb(&table_header, &active_table, &active_file, &active_section);
        }
        cur_len += line.len() + usize::from(!cur_lines.is_empty());
        cur_lines.push(line.to_string());
    }

    if !cur_lines.is_empty() {
        let body = cur_lines.join("\n");
        let idx = out.len();
        let should_emit = out
            .last()
            .is_none_or(|prev| !prev.ends_with(body.as_str()));
        if should_emit {
            emit_chunk(body, &chunk_breadcrumb, idx, &mut out);
        }
    }
    out
}

fn is_minified_json_line(trimmed: &str) -> bool {
    let clean = trimmed.trim_start_matches('\u{feff}');
    (clean.starts_with('{') || clean.starts_with('[')) && clean.contains("\":")
}

/// Detects an embedded multi-line table caption (`Table 1. ...` / `Table 2: ...`) followed by
/// dense short tabular cell/row lines, returning a compact `<caption> | Cols: <headers>` string
/// to prepend onto continuation chunks of the same table.
fn detect_embedded_table_breadcrumb(lines_all: &[&str], idx: usize) -> Option<String> {
    let trimmed = lines_all.get(idx)?.trim();
    if trimmed.len() < 12 || trimmed.len() > 180 {
        return None;
    }
    let rest = trimmed
        .strip_prefix("Table ")
        .or_else(|| trimmed.strip_prefix("TABLE "))?;
    let bytes = rest.as_bytes();
    let mut d = 0usize;
    // Allow plain (`Table 1.`), chapter-numbered (`Table 4-2 `, `Table 2.1 `), and appendix (`Table A.1 `).
    if d < bytes.len() && bytes[d].is_ascii_uppercase() && bytes.get(d + 1).is_some_and(|b| matches!(b, b'.' | b'-') || b.is_ascii_digit()) {
        d += 1;
        if d < bytes.len() && matches!(bytes[d], b'.' | b'-') {
            d += 1;
        }
    }
    let digit_start = d;
    while d < bytes.len() && d < digit_start + 3 && bytes[d].is_ascii_digit() {
        d += 1;
    }
    if d == digit_start || d >= bytes.len() {
        return None;
    }
    let mut has_sub_num = false;
    if matches!(bytes[d], b'-' | b'.')
        && bytes.get(d + 1).is_some_and(|b| b.is_ascii_digit())
    {
        has_sub_num = true;
        d += 1;
        let sub_start = d;
        while d < bytes.len() && d < sub_start + 3 && bytes[d].is_ascii_digit() {
            d += 1;
        }
    }
    if d >= bytes.len() {
        return None;
    }
    let valid_delim = if has_sub_num {
        bytes[d] == b' '
            || (matches!(bytes[d], b'.' | b':') && bytes.get(d + 1) == Some(&b' '))
    } else {
        matches!(bytes[d], b'.' | b':') && bytes.get(d + 1) == Some(&b' ')
    };
    if !valid_delim {
        return None;
    }

    // Verify that substantial short tabular cell/row lines follow (not a running prose paragraph).
    let mut tabular_lines = 0usize;
    let mut non_empty_seen = 0usize;
    let mut header_parts: Vec<&str> = Vec::new();
    let mut hit_data_row = false;
    for raw in lines_all.iter().skip(idx + 1) {
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        non_empty_seen += 1;
        if non_empty_seen > 45 {
            break;
        }
        let has_digit = t.bytes().any(|b| b.is_ascii_digit());
        let is_short = t.len() <= 44;
        if (is_short && (has_digit || t.contains('\t') || t.contains('|')))
            || (t.contains('\t') && has_digit)
        {
            tabular_lines += 1;
        }
        if !hit_data_row {
            let first_b = t.as_bytes()[0];
            let starts_numeric_cell = first_b.is_ascii_digit()
                || matches!(first_b, b'<' | b'>' | b'.' | b'+' | b'-')
                    && t.bytes().any(|b| b.is_ascii_digit());
            if starts_numeric_cell || t.len() > 48 || header_parts.len() >= 24 {
                hit_data_row = true;
            } else {
                header_parts.push(t);
            }
        }
    }
    if tabular_lines < 12 {
        return None;
    }

    let cap = compact_slice(trimmed, 96);
    if header_parts.len() >= 3 {
        let cols_joined = compact_slice(&header_parts.join(" "), 240);
        Some(format!("{cap} | Cols: {cols_joined}"))
    } else {
        Some(cap)
    }
}

struct MinifiedJsonCursor {
    pos: usize,
    brace_depth: usize,
    root_is_array: bool,
    section: Option<String>,
    entry_key: Option<String>,
    entry_label: Option<String>,
}

impl MinifiedJsonCursor {
    fn new(line: &str) -> Self {
        let root_is_array = line
            .trim_start_matches('\u{feff}')
            .trim_start()
            .starts_with('[');
        Self {
            pos: 0,
            brace_depth: 0,
            root_is_array,
            section: None,
            entry_key: None,
            entry_label: None,
        }
    }

    fn advance_to(&mut self, line: &str, target: usize) {
        let bytes = line.as_bytes();
        let len = bytes.len();
        let limit = target.min(len);
        while self.pos < limit {
            match bytes[self.pos] {
                b'{' => {
                    self.brace_depth += 1;
                    if self.root_is_array && self.brace_depth == 1 {
                        self.entry_key = None;
                        self.entry_label = None;
                    }
                    self.pos += 1;
                }
                b'}' => {
                    self.brace_depth = self.brace_depth.saturating_sub(1);
                    if self.root_is_array {
                        if self.brace_depth == 0 {
                            self.entry_key = None;
                            self.entry_label = None;
                        }
                    } else if self.brace_depth <= 1 {
                        self.section = None;
                        self.entry_key = None;
                        self.entry_label = None;
                    } else if self.brace_depth == 2 {
                        self.entry_key = None;
                        self.entry_label = None;
                    }
                    self.pos += 1;
                }
                b'"' => {
                    let s_start = self.pos + 1;
                    let mut j = s_start;
                    while j < len && bytes[j] != b'"' {
                        if bytes[j] == b'\\' {
                            j += 2;
                        } else {
                            j += 1;
                        }
                    }
                    if j >= len {
                        self.pos = len;
                        break;
                    }
                    let key_or_str = &line[s_start..j];
                    self.pos = j + 1;
                    let mut look = self.pos;
                    while look < len && bytes[look].is_ascii_whitespace() {
                        look += 1;
                    }
                    if look >= len || bytes[look] != b':' {
                        continue;
                    }
                    let mut val = look + 1;
                    while val < len && bytes[val].is_ascii_whitespace() {
                        val += 1;
                    }
                    if val >= len {
                        self.pos = len;
                        break;
                    }

                    if !self.root_is_array && self.brace_depth == 1 {
                        if matches!(bytes[val], b'{' | b'[') && !key_or_str.is_empty() && key_or_str.len() <= 40 {
                            self.section = Some(compact_slice(key_or_str, 40));
                            self.entry_key = None;
                            self.entry_label = None;
                        }
                    } else if !self.root_is_array && self.brace_depth == 2 {
                        if bytes[val] == b'{' && !key_or_str.is_empty() && key_or_str.len() <= 48 {
                            self.entry_key = Some(compact_slice(key_or_str, 48));
                            self.entry_label = None;
                        } else if (matches!(key_or_str, "id" | "name" | "title") || key_or_str.ends_with("_id"))
                            && bytes[val] == b'"'
                            && let Some((v_str, after)) = parse_json_str(line, val)
                        {
                            if !v_str.is_empty() && v_str.len() <= 64 {
                                if matches!(key_or_str, "id") || key_or_str.ends_with("_id") {
                                    self.entry_key = Some(compact_slice(v_str, 48));
                                } else {
                                    self.entry_label = Some(compact_slice(v_str, 64));
                                }
                            }
                            self.pos = after;
                            continue;
                        }
                    } else if ((!self.root_is_array && self.brace_depth == 3)
                        || (self.root_is_array && self.brace_depth == 1))
                        && (matches!(key_or_str, "id" | "name" | "title") || key_or_str.ends_with("_id"))
                        && bytes[val] == b'"'
                        && let Some((v_str, after)) = parse_json_str(line, val)
                    {
                        if !v_str.is_empty() && v_str.len() <= 64 {
                            if matches!(key_or_str, "id") || key_or_str.ends_with("_id") {
                                if self.entry_key.is_none() {
                                    self.entry_key = Some(compact_slice(v_str, 48));
                                }
                            } else if self.entry_label.is_none() {
                                self.entry_label = Some(compact_slice(v_str, 64));
                            }
                        }
                        self.pos = after;
                        continue;
                    }

                    // Advance past `:` and any quoted string value so embedded braces/quotes cannot leak.
                    if bytes[val] == b'"' {
                        if let Some((_, after)) = parse_json_str(line, val) {
                            self.pos = after;
                        } else {
                            self.pos = len;
                        }
                    } else {
                        self.pos = val;
                    }
                }
                _ => {
                    self.pos += 1;
                }
            }
        }
    }

    fn breadcrumb(&self) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        if let Some(ref s) = self.section {
            parts.push(s.clone());
        }
        match (&self.entry_key, &self.entry_label) {
            (Some(k), Some(lbl)) if k != lbl => parts.push(format!("{k} ({lbl})")),
            (Some(k), _) => parts.push(k.clone()),
            (None, Some(lbl)) => parts.push(lbl.clone()),
            (None, None) => {}
        }
        if parts.is_empty() {
            None
        } else {
            Some(format!("[JSON {}]", parts.join(" > ")))
        }
    }
}

/// Unescapes a JSON string literal slice (inside surrounding quotes), safely handling UTF-16
/// surrogate pairs, `\b`/`\f` escapes, and malformed escape sequences without panicking on UTF-8.
fn unescape_json_str(raw: &str) -> String {
    if !raw.contains('\\') {
        return raw.to_string();
    }
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        if bytes[i] == b'\\' && i + 1 < len {
            match bytes[i + 1] {
                b'n' => {
                    out.push('\n');
                    i += 2;
                }
                b'r' => {
                    out.push('\r');
                    i += 2;
                }
                b't' => {
                    out.push('\t');
                    i += 2;
                }
                b'b' => {
                    out.push('\x08');
                    i += 2;
                }
                b'f' => {
                    out.push('\x0C');
                    i += 2;
                }
                b'"' => {
                    out.push('"');
                    i += 2;
                }
                b'\\' => {
                    out.push('\\');
                    i += 2;
                }
                b'/' => {
                    out.push('/');
                    i += 2;
                }
                b'u' if i + 6 <= len => {
                    if let Ok(hex) = std::str::from_utf8(&bytes[i + 2..i + 6])
                        && let Ok(code) = u16::from_str_radix(hex, 16)
                    {
                        if (0xD800..=0xDBFF).contains(&code)
                            && i + 12 <= len
                            && &bytes[i + 6..i + 8] == b"\\u"
                            && let Ok(lo_hex) = std::str::from_utf8(&bytes[i + 8..i + 12])
                            && let Ok(low) = u16::from_str_radix(lo_hex, 16)
                            && (0xDC00..=0xDFFF).contains(&low)
                        {
                            let cp = 0x10000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                                i += 12;
                                continue;
                            }
                        } else if let Some(ch) = char::from_u32(u32::from(code)) {
                            out.push(ch);
                            i += 6;
                            continue;
                        }
                    }
                    out.push('\\');
                    i += 1;
                }
                _ => {
                    if let Some(ch) = raw[i + 1..].chars().next() {
                        out.push(ch);
                        i += 1 + ch.len_utf8();
                    } else {
                        break;
                    }
                }
            }
        } else if let Some(ch) = raw[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Detects JSON conversation/demonstration arrays (`[[{"role": "user", "content": ...},
/// {"role": "assistant", "content": ...}], ...]` or flat `[{"role": ..., "content": ...}, ...]`)
/// as well as object-wrapped multi-session chat exports (`{"sessions": [[{role, content}, ...]],
/// "session_dates": [...]}` / `{"messages": [...]}`) and chunks them so every user passage stays
/// paired with its trailing question/prompt, assistant reply, and session timestamp.
/// Returns `None` for non-conversation JSON or prose.
fn try_chunk_json_conversation_array(
    text: &str,
    max_chars: usize,
    eff_overlap: usize,
) -> Option<Vec<String>> {
    let trimmed = text.trim_start_matches('\u{feff}').trim_start();
    if trimmed.starts_with('{') {
        return try_chunk_json_object_conversation(trimmed, max_chars, eff_overlap);
    }
    if !trimmed.starts_with('[') {
        return None;
    }
    let probe = &trimmed[..trimmed.floor_char_boundary(trimmed.len().min(2048))];
    if !probe.contains("\"role\"") || !probe.contains("\"content\"") {
        return None;
    }

    // O(N) scan extracting `(role, content)` objects cleanly while respecting quoted strings.
    let bytes = trimmed.as_bytes();
    let len = bytes.len();
    let mut messages: Vec<(String, String)> = Vec::new();
    let mut i = 0usize;
    let mut in_obj = false;
    let mut obj_depth = 0usize;
    let mut cur_role: Option<String> = None;
    let mut cur_content: Option<String> = None;

    while i < len {
        match bytes[i] {
            b'{' => {
                if !in_obj {
                    in_obj = true;
                    obj_depth = 1;
                    cur_role = None;
                    cur_content = None;
                } else {
                    obj_depth += 1;
                }
                i += 1;
            }
            b'}' => {
                if in_obj {
                    obj_depth = obj_depth.saturating_sub(1);
                    if obj_depth == 0 {
                        in_obj = false;
                        if let (Some(r), Some(c)) = (cur_role.take(), cur_content.take()) {
                            messages.push((r, c));
                        }
                    }
                }
                i += 1;
            }
            b'"' => {
                let Some((s, after)) = parse_json_str(trimmed, i) else {
                    break;
                };
                i = after;
                if !in_obj || obj_depth != 1 {
                    continue;
                }
                let mut look = i;
                while look < len && bytes[look].is_ascii_whitespace() {
                    look += 1;
                }
                if look >= len || bytes[look] != b':' {
                    continue;
                }
                let mut val = look + 1;
                while val < len && bytes[val].is_ascii_whitespace() {
                    val += 1;
                }
                if val < len && bytes[val] == b'"' {
                    if let Some((v_raw, v_after)) = parse_json_str(trimmed, val) {
                        if s == "role" {
                            cur_role = Some(unescape_json_str(v_raw));
                        } else if s == "content" {
                            cur_content = Some(unescape_json_str(v_raw));
                        }
                        i = v_after;
                    } else {
                        break;
                    }
                } else {
                    i = val;
                }
            }
            _ => {
                i += 1;
            }
        }
    }

    // Group adjacent `(user, assistant)` pairs; require >= 4 pairs so small JSON configs stay untouched.
    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut idx = 0usize;
    while idx < messages.len() {
        if messages[idx].0.eq_ignore_ascii_case("user")
            && idx + 1 < messages.len()
            && messages[idx + 1].0.eq_ignore_ascii_case("assistant")
        {
            pairs.push((messages[idx].1.clone(), messages[idx + 1].1.clone()));
            idx += 2;
        } else {
            idx += 1;
        }
    }
    if pairs.len() < 4 || pairs.len() * 2 < messages.len() / 2 {
        return None;
    }

    let mut out: Vec<String> = Vec::new();
    let mut cur_buf = String::new();
    let mut turn_num = 0usize;

    for (raw_user, raw_asst) in pairs {
        turn_num += 1;
        let u = raw_user.trim();
        let a = raw_asst.trim();
        let formatted = if let Some(lbl) = resolve_dialogue_choice_label(u, a) {
            format!("[Dialogue #{turn_num}]\n{u}\nAssistant: {a} ({lbl})")
        } else {
            format!("[Dialogue #{turn_num}]\n{u}\nAssistant: {a}")
        };
        if formatted.len() <= max_chars {
            let add_len = formatted.len() + if cur_buf.is_empty() { 0 } else { 2 };
            if !cur_buf.is_empty() && cur_buf.len() + add_len > max_chars {
                out.push(std::mem::take(&mut cur_buf));
            }
            if !cur_buf.is_empty() {
                cur_buf.push_str("\n\n");
            }
            cur_buf.push_str(&formatted);
            continue;
        }

        if !cur_buf.is_empty() {
            out.push(std::mem::take(&mut cur_buf));
        }

        // Long user turn: preserve any compact trailing prompt/question paragraphs (<=320 bytes)
        // plus the paired Assistant reply on every chunk split from this turn.
        let a_clip = if a.len() <= 256 {
            a
        } else {
            &a[..a.floor_char_boundary(256)]
        };
        let mut tail_start = u.len();
        if let Some(paras) = split_trailing_prompt_block(u, 320, max_chars / 2) {
            tail_start = paras;
        }
        let body = u[..tail_start].trim_end();
        let tail = u[tail_start..].trim();
        let header = format!("[Dialogue #{turn_num}]");
        let footer = if tail.is_empty() {
            format!("Assistant: {a_clip}")
        } else {
            format!("{tail}\nAssistant: {a_clip}")
        };
        let overhead = header.len() + footer.len() + 2;
        let body_budget = max_chars.saturating_sub(overhead).max(max_chars / 2);

        if body.is_empty() {
            out.push(format!("{header}\n{footer}"));
            continue;
        }

        let mut start = 0usize;
        while start < body.len() {
            let mut end = (start + body_budget).min(body.len());
            while end < body.len() && !body.is_char_boundary(end) {
                end -= 1;
            }
            if end < body.len() {
                let slice = &body[start..end];
                let min_cut = body_budget / 2;
                if let Some(nl) = slice.rfind('\n')
                    && nl > min_cut
                {
                    end = start + nl;
                } else if let Some(sp) = slice.rfind(' ')
                    && sp > min_cut
                {
                    end = start + sp;
                }
            }
            if end <= start {
                end = body.len();
            }
            let piece = body[start..end].trim();
            if !piece.is_empty() {
                out.push(format!("{header}\n{piece}\n{footer}"));
            }
            if end >= body.len() {
                break;
            }
            let mut next_start = end.saturating_sub(eff_overlap);
            while next_start < end && !body.is_char_boundary(next_start) {
                next_start += 1;
            }
            if next_start > start
                && let Some(rel) = body[next_start..end].find(' ')
                && rel < 48
            {
                next_start += rel + 1;
            }
            start = if next_start > start { next_start } else { end };
        }
    }
    if !cur_buf.is_empty() {
        out.push(cur_buf);
    }

    if out.is_empty() { None } else { Some(out) }
}

/// Resolves a single-letter multiple-choice reply (e.g. `A` or `(A)`) against an explicit
/// `(A) <label>` option line in the paired user turn so recalled few-shot demonstrations preserve
/// the chosen label alongside the option letter.
fn resolve_dialogue_choice_label<'a>(user_turn: &'a str, asst_reply: &str) -> Option<&'a str> {
    let trimmed = asst_reply.trim();
    let b = trimmed.as_bytes();
    let letter = if b.len() == 1 && b[0].is_ascii_uppercase() {
        b[0]
    } else if b.len() == 3 && b[0] == b'(' && b[1].is_ascii_uppercase() && b[2] == b')' {
        b[1]
    } else {
        return None;
    };
    let needle = [b'(', letter, b')'];
    let needle_str = std::str::from_utf8(&needle).ok()?;
    for line in user_turn.lines() {
        if let Some(pos) = line.find(needle_str) {
            let after = line[pos + 3..].trim();
            if !after.is_empty() && after.len() <= 48 {
                return Some(after);
            }
        }
    }
    None
}

/// Chunks an object-wrapped multi-session or single-session JSON chat export
/// (e.g., `{"date": "...", "session_dates": [...], "sessions": [[{role, content}, ...]]}`
/// or `{"messages": [{role, content}, ...]}`) into clean, unescaped, turn-paired passages
/// carrying each session's timestamp breadcrumb.
fn try_chunk_json_object_conversation(
    trimmed: &str,
    max_chars: usize,
    eff_overlap: usize,
) -> Option<Vec<String>> {
    let probe = &trimmed[..trimmed.floor_char_boundary(trimmed.len().min(16384))];
    if !probe.contains("\"role\"") || !probe.contains("\"content\"") {
        return None;
    }

    let bytes = trimmed.as_bytes();
    let len = bytes.len();
    let mut ref_date: Option<String> = None;
    let mut session_dates: Vec<String> = Vec::new();
    let mut sessions: Vec<Vec<(String, String)>> = Vec::new();

    let mut i = 0usize;
    let mut depth = 0usize; // combined `{` / `[` nesting depth
    let mut in_dates_arr = false;
    let mut dates_arr_depth = 0usize;
    let mut in_sessions_val = false;
    let mut sessions_root_depth = 0usize;
    let mut in_nested_session = false;
    let mut cur_session: Vec<(String, String)> = Vec::new();
    let mut in_msg_obj = false;
    let mut msg_obj_depth = 0usize;
    let mut cur_role: Option<String> = None;
    let mut cur_content: Option<String> = None;

    while i < len {
        match bytes[i] {
            b'{' => {
                depth += 1;
                if in_sessions_val && !in_msg_obj {
                    in_msg_obj = true;
                    msg_obj_depth = depth;
                    cur_role = None;
                    cur_content = None;
                }
                i += 1;
            }
            b'}' => {
                if in_msg_obj && depth == msg_obj_depth {
                    in_msg_obj = false;
                    if let (Some(r), Some(c)) = (cur_role.take(), cur_content.take()) {
                        cur_session.push((r, c));
                    }
                }
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'[' => {
                depth += 1;
                if in_sessions_val && depth == sessions_root_depth + 1 {
                    in_nested_session = true;
                    cur_session.clear();
                }
                i += 1;
            }
            b']' => {
                if in_dates_arr && depth == dates_arr_depth {
                    in_dates_arr = false;
                } else if in_sessions_val {
                    if in_nested_session && depth == sessions_root_depth + 1 {
                        in_nested_session = false;
                        if !cur_session.is_empty() {
                            sessions.push(std::mem::take(&mut cur_session));
                        }
                    } else if depth == sessions_root_depth {
                        if !cur_session.is_empty() {
                            sessions.push(std::mem::take(&mut cur_session));
                        }
                        in_sessions_val = false;
                    }
                }
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'"' => {
                let Some((s, after)) = parse_json_str(trimmed, i) else {
                    break;
                };
                i = after;

                if in_dates_arr && depth == dates_arr_depth {
                    session_dates.push(unescape_json_str(s));
                    continue;
                }

                // Check for `"key": value` at root object (`depth == 1`) or message object.
                let mut look = i;
                while look < len && bytes[look].is_ascii_whitespace() {
                    look += 1;
                }
                if look >= len || bytes[look] != b':' {
                    continue;
                }
                let mut val = look + 1;
                while val < len && bytes[val].is_ascii_whitespace() {
                    val += 1;
                }

                if depth == 1 {
                    let key_lower = s.to_ascii_lowercase();
                    if val < len && bytes[val] == b'"' {
                        if let Some((v_raw, v_after)) = parse_json_str(trimmed, val) {
                            if ref_date.is_none()
                                && (key_lower == "date"
                                    || key_lower.ends_with("_date")
                                    || key_lower == "exported_at")
                                && !v_raw.is_empty()
                                && v_raw.len() <= 48
                            {
                                ref_date = Some(unescape_json_str(v_raw));
                            }
                            i = v_after;
                        } else {
                            break;
                        }
                    } else if val < len && bytes[val] == b'[' {
                        if session_dates.is_empty()
                            && (key_lower.ends_with("dates") || key_lower.ends_with("timestamps"))
                        {
                            depth += 1;
                            in_dates_arr = true;
                            dates_arr_depth = depth;
                            i = val + 1;
                        } else if sessions.is_empty()
                            && (key_lower.contains("session")
                                || key_lower.contains("message")
                                || key_lower.contains("conversation")
                                || key_lower.contains("dialogue"))
                        {
                            depth += 1;
                            in_sessions_val = true;
                            sessions_root_depth = depth;
                            i = val + 1;
                        } else {
                            i = val;
                        }
                    } else {
                        i = val;
                    }
                } else if in_msg_obj && depth == msg_obj_depth {
                    if val < len && bytes[val] == b'"' {
                        if let Some((v_raw, v_after)) = parse_json_str(trimmed, val) {
                            if s == "role" {
                                cur_role = Some(unescape_json_str(v_raw));
                            } else if s == "content" {
                                cur_content = Some(unescape_json_str(v_raw));
                            }
                            i = v_after;
                        } else {
                            break;
                        }
                    } else {
                        i = val;
                    }
                }
            }
            _ => {
                i += 1;
            }
        }
    }

    let total_msgs: usize = sessions.iter().map(Vec::len).sum();
    if total_msgs < 8 {
        return None;
    }

    let mut out: Vec<String> = Vec::new();
    for (s_idx, msgs) in sessions.into_iter().enumerate() {
        let mut header = format!("[Dialogue Session #{}", s_idx + 1);
        if let Some(d) = session_dates.get(s_idx)
            && !d.trim().is_empty()
        {
            header.push_str(" | ");
            header.push_str(d.trim());
        }
        if let Some(ref rd) = ref_date {
            header.push_str(" | ref=");
            header.push_str(rd.trim());
        }
        header.push(']');

        let body_budget = max_chars.saturating_sub(header.len() + 1).max(max_chars / 2);
        let mut cur_buf = String::new();

        for (role, content) in msgs {
            let role_label = if role.eq_ignore_ascii_case("user") {
                "User"
            } else if role.eq_ignore_ascii_case("assistant") {
                "Assistant"
            } else {
                role.as_str()
            };
            let turn = format!("{role_label}: {}", content.trim());
            if turn.len() <= body_budget {
                let add = turn.len() + if cur_buf.is_empty() { 0 } else { 2 };
                if !cur_buf.is_empty() && cur_buf.len() + add > body_budget {
                    out.push(format!("{header}\n{cur_buf}"));
                    cur_buf.clear();
                }
                if !cur_buf.is_empty() {
                    cur_buf.push_str("\n\n");
                }
                cur_buf.push_str(&turn);
                continue;
            }

            // Keep a short preceding User prompt attached to a long Assistant reply instead of
            // emitting an orphan 150-byte prompt chunk separated from the reply that answers it.
            let combined_turn = if !cur_buf.is_empty() && cur_buf.len() <= 350 {
                let prefix = std::mem::take(&mut cur_buf);
                format!("{prefix}\n\n{turn}")
            } else {
                if !cur_buf.is_empty() {
                    out.push(format!("{header}\n{cur_buf}"));
                    cur_buf.clear();
                }
                turn
            };

            let mut start = 0usize;
            while start < combined_turn.len() {
                let mut end = (start + body_budget).min(combined_turn.len());
                while end < combined_turn.len() && !combined_turn.is_char_boundary(end) {
                    end -= 1;
                }
                if end < combined_turn.len() {
                    let slice = &combined_turn[start..end];
                    let min_cut = body_budget / 2;
                    if let Some(nl) = slice.rfind('\n')
                        && nl > min_cut
                    {
                        end = start + nl;
                    } else if let Some(sp) = slice.rfind(' ')
                        && sp > min_cut
                    {
                        end = start + sp;
                    }
                }
                if end <= start {
                    end = combined_turn.len();
                }
                let piece = combined_turn[start..end].trim();
                if !piece.is_empty() {
                    out.push(format!("{header}\n{piece}"));
                }
                if end >= combined_turn.len() {
                    break;
                }
                let mut next_start = end.saturating_sub(eff_overlap);
                while next_start < end && !combined_turn.is_char_boundary(next_start) {
                    next_start += 1;
                }
                if next_start > start
                    && let Some(rel) = combined_turn[next_start..end].find(' ')
                    && rel < 48
                {
                    next_start += rel + 1;
                }
                start = if next_start > start { next_start } else { end };
            }
        }
        if !cur_buf.is_empty() {
            out.push(format!("{header}\n{cur_buf}"));
        }
    }

    if out.is_empty() { None } else { Some(out) }
}

/// Finds the byte start of a compact trailing `\n\n`-delimited prompt/question footer (up to
/// `max_tail_bytes` total) while leaving at least `min_body_bytes` of leading body text.
fn split_trailing_prompt_block(
    u: &str,
    max_tail_bytes: usize,
    min_body_bytes: usize,
) -> Option<usize> {
    let mut best: Option<usize> = None;
    let mut search_end = u.len();
    for _ in 0..3 {
        let Some(pos) = u[..search_end].rfind("\n\n") else {
            break;
        };
        let cand_start = pos + 2;
        let tail_len = u.len().saturating_sub(cand_start);
        if tail_len == 0 || tail_len > max_tail_bytes || pos < min_body_bytes {
            break;
        }
        best = Some(cand_start);
        search_end = pos;
    }
    best
}

fn parse_json_str(line: &str, quote_pos: usize) -> Option<(&str, usize)> {
    let bytes = line.as_bytes();
    if quote_pos >= bytes.len() || bytes[quote_pos] != b'"' {
        return None;
    }
    let start = quote_pos + 1;
    let mut k = start;
    while k < bytes.len() && bytes[k] != b'"' {
        if bytes[k] == b'\\' {
            k += 2;
        } else {
            k += 1;
        }
    }
    if k < bytes.len() {
        Some((&line[start..k], k + 1))
    } else {
        None
    }
}

/// Collects exact byte offsets immediately after top-level entity records close (including any
/// trailing comma) in a minified JSON document:
/// - `[ {...}, {...} ]` (root array of objects)
/// - `{ "section": [ {...}, {...} ] }` (root object -> array of objects)
/// - `{ "section": { "id": {...}, "id2": {...} } }` (root object -> map of entity objects)
///
/// Uses a true JSON container stack (skipping quoted strings) so deeply nested objects such as
/// `"qualifiers": {"role": [{...}]},` never false-trigger as entity boundaries.
fn minified_json_entity_boundaries(line: &str) -> Vec<usize> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut stack: Vec<u8> = Vec::with_capacity(16);
    let mut cuts = Vec::new();
    let mut i = 0usize;
    while i < len {
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < len && bytes[i] != b'"' {
                    if bytes[i] == b'\\' {
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                if i < len {
                    i += 1;
                }
            }
            b'{' | b'[' => {
                stack.push(bytes[i]);
                i += 1;
            }
            b'}' => {
                let popped = stack.pop();
                i += 1;
                if popped == Some(b'{')
                    && matches!(
                        stack.as_slice(),
                        [b'['] | [b'{', b'['] | [b'{', b'{']
                    )
                {
                    let mut cut = i;
                    while cut < len && bytes[cut].is_ascii_whitespace() {
                        cut += 1;
                    }
                    if cut < len && bytes[cut] == b',' {
                        cuts.push(cut + 1);
                    }
                }
            }
            b']' => {
                let _ = stack.pop();
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    cuts
}

fn chunk_minified_json_line(line: &str, max_chars: usize, eff_overlap: usize, out: &mut Vec<String>) {
    let entity_cuts = minified_json_entity_boundaries(line);
    let mut cursor = MinifiedJsonCursor::new(line);
    let mut start = 0usize;
    while start < line.len() {
        cursor.advance_to(line, start);
        let bc = cursor.breadcrumb();
        let bc_overhead = bc.as_ref().map_or(0, |b| b.len() + 1);
        let body_budget = max_chars.saturating_sub(bc_overhead).max(max_chars / 2);

        let mut end = (start + body_budget).min(line.len());
        while end < line.len() && !line.is_char_boundary(end) {
            end -= 1;
        }
        let mut hit_entity_boundary = false;
        let min_entity_cut = start + body_budget / 4;
        // First prefer splitting cleanly at an exact top-level JSON entity boundary
        // so a chunk never mixes one entity's breadcrumb/tail with the next entity's attributes.
        let idx = entity_cuts.partition_point(|&pos| pos <= end);
        if idx > 0
            && entity_cuts[idx - 1] > min_entity_cut
            && (end < line.len() || cursor.entry_key.is_some())
        {
            end = entity_cuts[idx - 1];
            hit_entity_boundary = true;
        } else if end < line.len() {
            let slice = &line[start..end];
            let min_cut = body_budget / 2;
            // Otherwise prefer splitting right after a JSON object/array delimiter in the second half.
            let struct_cut = ["}, \"", "},\"", "}, {", "},{", "], \"", "],\"", "}, ", "], "]
                .iter()
                .filter_map(|pat| slice.rfind(pat).map(|pos| pos + 2))
                .filter(|&cut| cut > min_cut && start + cut <= end)
                .max();
            if let Some(cut) = struct_cut {
                end = start + cut;
            } else if let Some(sp) = slice.rfind(' ')
                && sp > min_cut
            {
                end = start + sp;
            }
            while end < line.len() && !line.is_char_boundary(end) {
                end -= 1;
            }
        }
        if end <= start {
            end = line.len();
        }
        let piece = line[start..end].trim();
        if !piece.is_empty() {
            if !out.is_empty()
                && let Some(ref b) = bc
            {
                out.push(format!("{b}\n{piece}"));
            } else {
                out.push(piece.to_string());
            }
        }
        if end >= line.len() {
            break;
        }
        // Do not overlap back across a clean entity boundary (prevents previous entity's tail
        // and stale breadcrumb from leaking onto the start of the next entity).
        if hit_entity_boundary {
            let mut next_start = end;
            while next_start < line.len() && line.as_bytes()[next_start].is_ascii_whitespace() {
                next_start += 1;
            }
            start = if next_start > start { next_start } else { end };
            continue;
        }
        let mut next_start = end.saturating_sub(eff_overlap);
        while next_start < end && !line.is_char_boundary(next_start) {
            next_start += 1;
        }
        // Snap overlap start forward past partial tokens to a clean delimiter when nearby.
        if next_start > start && next_start < end {
            let mut win_end = (next_start + 48).min(end);
            while win_end < end && !line.is_char_boundary(win_end) {
                win_end += 1;
            }
            if let Some(rel) = line[next_start..win_end].find([',', ' ']) {
                let snapped = next_start + rel + 1;
                if snapped < end && line.is_char_boundary(snapped) {
                    next_start = snapped;
                }
            }
        }
        start = if next_start > start { next_start } else { end };
    }
}

fn compact_slice(s: &str, max_bytes: usize) -> String {
    let mut out = String::new();
    let mut prev_space = false;
    for ch in s.trim().chars() {
        let is_ws = ch.is_whitespace();
        if is_ws {
            if !prev_space {
                out.push(' ');
            }
            prev_space = true;
        } else {
            out.push(ch);
            prev_space = false;
        }
        if out.len() >= max_bytes {
            break;
        }
    }
    out.trim().to_string()
}

fn count_multi_space_gaps(line: &str) -> usize {
    let b = line.as_bytes();
    b.windows(2)
        .enumerate()
        .filter(|&(i, w)| w == b"  " && (i == 0 || b[i - 1] != b' '))
        .count()
}

fn detect_table_header_line(lines: &[&str]) -> Option<String> {
    if lines.len() < 5 {
        return None;
    }
    let first = lines[0].trim_end();
    if first.len() < 12 || first.len() > 600 {
        return None;
    }
    let trimmed = first.trim_start();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return None;
    }
    let tabs = first.bytes().filter(|&b| b == b'\t').count();
    let pipes = first.bytes().filter(|&b| b == b'|').count();
    let commas = first.bytes().filter(|&b| b == b',').count();
    let gaps = count_multi_space_gaps(first);

    let looks_tabular = tabs >= 2 || pipes >= 2 || commas >= 4 || gaps >= 3;
    if !looks_tabular {
        return None;
    }
    // Verify at least 3 of the next 5 non-empty lines share the same structural shape.
    let mut matched = 0usize;
    for l in lines.iter().skip(1).filter(|l| !l.trim().is_empty()).take(5) {
        let ok = if tabs >= 2 {
            l.bytes().filter(|&b| b == b'\t').count() >= 2
        } else if pipes >= 2 {
            l.bytes().filter(|&b| b == b'|').count() >= 2
        } else if commas >= 4 {
            l.bytes().filter(|&b| b == b',').count() >= 3
        } else {
            count_multi_space_gaps(l) >= 3
        };
        if ok {
            matched += 1;
        }
    }
    if matched >= 3 {
        Some(compact_slice(first, 180))
    } else {
        None
    }
}

fn detect_json_meta_breadcrumb(text: &str) -> Option<String> {
    let trimmed = text.trim_start();
    if !trimmed.starts_with('{') {
        return None;
    }
    let head = &trimmed[..trimmed.floor_char_boundary(trimmed.len().min(700))];
    let mut pairs: Vec<String> = Vec::new();
    for line in head.lines().take(24) {
        let t = line.trim().trim_end_matches(',');
        if let Some((k, v)) = t.split_once(':') {
            let k = k.trim().trim_matches('"');
            let v = v.trim();
            if !k.is_empty()
                && !v.starts_with('{')
                && !v.starts_with('[')
                && v.len() <= 64
                && pairs.len() < 6
            {
                pairs.push(format!("{k}={}", v.trim_matches('"')));
            }
        }
    }
    if pairs.is_empty() {
        None
    } else {
        Some(pairs.join(", "))
    }
}

fn is_markdown_heading_doc(lines: &[&str]) -> bool {
    let mut md_headings = 0usize;
    let mut code_lines = 0usize;
    let mut in_fence = false;
    for raw in lines {
        let line = raw.trim_end();
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if !in_fence && (line.starts_with("## ") || line.starts_with("### ")) && line.len() <= 120 {
            md_headings += 1;
        }
        let t = line.trim_start();
        if t.starts_with("def ")
            || t.starts_with("async def ")
            || t.starts_with("class ")
            || t.starts_with("import ")
            || t.starts_with("from ")
            || t.starts_with("fn ")
            || t.starts_with("pub fn ")
            || t.starts_with("struct ")
            || t.starts_with("pub struct ")
            || t.starts_with("#include ")
            || t.starts_with("function ")
            || t.starts_with("export function ")
        {
            code_lines += 1;
        }
    }
    md_headings >= 4 && code_lines < 20
}

fn count_code_file_markers(lines: &[&str]) -> usize {
    let mut count = 0usize;
    let mut in_fence = false;
    for raw in lines {
        let line = raw.trim_end();
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if !in_fence && detect_code_file_marker(line).is_some() {
            count += 1;
            if count >= 2 {
                return count;
            }
        }
    }
    count
}

/// Detects an explicit unindented file-path header in multi-file code bundles (`git diff`,
/// `repomix` `<file path="...">`, `=== path/file.ext ===`, `File: path/file.ext`, or
/// `# path/file.ext`).
fn detect_code_file_marker(line: &str) -> Option<String> {
    if line.len() < 5
        || line.len() > 180
        || line.starts_with(' ')
        || line.starts_with('\t')
    {
        return None;
    }
    let trimmed = line.trim();

    // 1. Unified git diff header: `diff --git a/foo.rs b/foo.rs`
    if let Some(rest) = trimmed.strip_prefix("diff --git ") {
        let b_part = rest.split_whitespace().nth(1)?;
        let path = b_part.strip_prefix("b/").unwrap_or(b_part);
        return looks_like_file_path(path).then(|| path.to_string());
    }

    // 2. XML file tag: `<file path="src/main.rs">` or `<file name="src/main.rs">`
    if trimmed.starts_with("<file ") && trimmed.ends_with('>') {
        for attr in ["path=\"", "name=\""] {
            if let Some(pos) = trimmed.find(attr) {
                let after = &trimmed[pos + attr.len()..];
                if let Some(end_q) = after.find('"') {
                    let path = &after[..end_q];
                    if looks_like_file_path(path) {
                        return Some(path.to_string());
                    }
                }
            }
        }
        return None;
    }

    // 3. Banner delimiters: `=== path/file.ext ===` or `--- path/file.ext ---`
    for ch in ['=', '-'] {
        let prefix = if ch == '=' { "===" } else { "---" };
        if trimmed.starts_with(prefix) && trimmed.ends_with(prefix) {
            let inner = trimmed.trim_matches(ch).trim();
            let inner = inner.strip_prefix("File:").map(str::trim).unwrap_or(inner);
            if looks_like_file_path(inner) {
                return Some(inner.to_string());
            }
        }
    }

    // 4. Explicit `File: path/file.ext` (with optional `//`, `#`, or `##` comment/heading prefix)
    let without_prefix = trimmed
        .strip_prefix("//")
        .or_else(|| trimmed.strip_prefix("###"))
        .or_else(|| trimmed.strip_prefix("##"))
        .or_else(|| trimmed.strip_prefix('#'))
        .map(str::trim_start)
        .unwrap_or(trimmed);
    if let Some(rest) = without_prefix
        .strip_prefix("File:")
        .or_else(|| without_prefix.strip_prefix("FILE:"))
    {
        let path = rest.trim().trim_matches(['`', '"', '\'']);
        if looks_like_file_path(path) {
            return Some(path.to_string());
        }
    }

    // 5. Markdown file-link heading: `## [path/file.ext](...)` or bare `# path/file.ext`
    if let Some(rest) = trimmed
        .strip_prefix("### ")
        .or_else(|| trimmed.strip_prefix("## "))
        .or_else(|| trimmed.strip_prefix("# "))
    {
        let rest = rest.trim();
        if let Some(after_br) = rest.strip_prefix('[')
            && let Some(end_br) = after_br.find("](")
        {
            let path = after_br[..end_br].trim().trim_matches('`');
            if looks_like_file_path(path) {
                return Some(path.to_string());
            }
        }
        let clean = rest.trim_matches('`');
        if looks_like_file_path(clean) && (clean.contains('/') || clean.contains('.')) {
            return Some(clean.to_string());
        }
    }

    None
}

fn looks_like_file_path(s: &str) -> bool {
    if s.len() < 3 || s.len() > 140 || s.contains("://") || s.contains("..") {
        return false;
    }
    if !s
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'/' | b'-' | b'@' | b'+'))
    {
        return false;
    }
    let basename = s.rsplit('/').next().unwrap_or(s);
    if matches!(basename, "Makefile" | "Dockerfile" | "Jenkinsfile" | "Justfile") {
        return true;
    }
    let Some((stem, ext)) = basename.rsplit_once('.') else {
        return false;
    };
    !stem.is_empty()
        && (1..=8).contains(&ext.len())
        && ext.bytes().all(|b| b.is_ascii_alphanumeric())
        && ext.bytes().any(|b| b.is_ascii_alphabetic())
        && !ext.eq_ignore_ascii_case("com")
        && !ext.eq_ignore_ascii_case("org")
        && !ext.eq_ignore_ascii_case("net")
}

fn update_heading_marker(line: &str, active_section: &mut Option<String>) -> bool {
    if (line.starts_with("## ") || line.starts_with("### ")) && line.len() <= 120 {
        let clean = line.trim_start_matches('#').trim();
        if !clean.is_empty() {
            *active_section = Some(compact_slice(clean, 80));
            return true;
        }
    }
    false
}

/// Extracts the trailing standalone 2-letter uppercase ASCII code (e.g. ISO-3166 country/region
/// or currency/status code) from a structured multi-word string cell without heap allocation.
#[inline]
fn extract_trailing_two_letter_code(cell: &str) -> Option<&str> {
    let bytes = cell.as_bytes();
    let mut i = bytes.len();
    while i > 0 {
        while i > 0
            && (bytes[i - 1].is_ascii_whitespace()
                || matches!(bytes[i - 1], b',' | b';' | b'|' | b'(' | b')' | b'"' | b'\''))
        {
            i -= 1;
        }
        let end = i;
        while i > 0
            && !(bytes[i - 1].is_ascii_whitespace()
                || matches!(bytes[i - 1], b',' | b';' | b'|' | b'(' | b')' | b'"' | b'\''))
        {
            i -= 1;
        }
        if end - i == 2 && bytes[i].is_ascii_uppercase() && bytes[i + 1].is_ascii_uppercase() {
            return cell.get(i..end);
        }
    }
    None
}

// ============================================================================
// Zero-dependency structured-data auto-profiler (tables + JSON logs)
// ============================================================================

/// Scans a long structured document (CSV/TSV/pipe/fixed-width table or JSON multi-entity /
/// multi-round log) and returns a compact, exact factual summary suitable for storing as an
/// `is_summary = true` orbital record. Returns `None` for plain prose or code repositories.
pub fn profile_structured_document(text: &str) -> Option<String> {
    let trimmed = text.trim_start_matches('\u{feff}').trim_start();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return profile_structured_json(trimmed);
    }
    profile_tabular_document(trimmed)
}

#[derive(Clone, Copy)]
enum TableFormat {
    Delim(u8),
    FixedWidth,
}

fn split_fixed_width_header(header: &str) -> Option<(Vec<String>, Vec<usize>)> {
    // Right-aligned fixed-width tables (such as pandas DataFrame.to_string()) place 2+ spaces
    // between column headers, with each column's values ending at the column header's right edge.
    let bytes = header.as_bytes();
    let mut names = Vec::new();
    let mut ends = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i] == b' ' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        while i < bytes.len() {
            if bytes[i] == b' ' && i + 1 < bytes.len() && bytes[i + 1] == b' ' {
                break;
            }
            i += 1;
        }
        let name = header[start..i].trim();
        if !name.is_empty() {
            names.push(name.to_string());
            ends.push(i);
        }
    }
    if names.len() >= 4 {
        Some((names, ends))
    } else {
        None
    }
}

fn split_fixed_width_row<'a>(line: &'a str, ends: &[usize]) -> Vec<&'a str> {
    let mut fields = Vec::with_capacity(ends.len());
    let mut prev = 0usize;
    for (idx, &end_col) in ends.iter().enumerate() {
        if prev >= line.len() {
            fields.push("");
            continue;
        }
        let mut cut = if idx + 1 == ends.len() {
            line.len()
        } else {
            end_col.min(line.len())
        };
        while cut < line.len() && !line.is_char_boundary(cut) {
            cut += 1;
        }
        // If a right-aligned value slightly extends past the header end before a space, walk to space.
        if idx + 1 < ends.len() && cut < line.len() && line.as_bytes()[cut] != b' ' {
            if let Some(rel) = line[cut..].find(' ') {
                cut += rel;
            } else {
                cut = line.len();
            }
        }
        let slice = if cut >= prev { &line[prev..cut] } else { "" };
        fields.push(slice.trim());
        prev = cut;
    }
    fields
}

fn parse_numeric_cell(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty()
        || t.eq_ignore_ascii_case("nan")
        || t.eq_ignore_ascii_case("nat")
        || t.eq_ignore_ascii_case("null")
        || t.eq_ignore_ascii_case("none")
    {
        return None;
    }
    let stripped = t
        .trim_start_matches(['$', '€', '£'])
        .trim_end_matches('%');
    if stripped.is_empty() {
        return None;
    }
    if stripped.contains(',') {
        stripped.replace(',', "").parse::<f64>().ok().filter(|v| v.is_finite())
    } else {
        stripped.parse::<f64>().ok().filter(|v| v.is_finite())
    }
}

fn parse_iso_year(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.len() >= 10
        && t.as_bytes()[4] == b'-'
        && t.as_bytes()[7] == b'-'
        && let Ok(y) = t[..4].parse::<u32>()
        && (1900..=2100).contains(&y)
    {
        return Some(f64::from(y));
    }
    None
}

/// Strips UTF-8 BOM, leading blank/comment lines (`#`, `//`), and optional Excel `sep=<ch>`
/// directives from tabular files so the header line can be parsed cleanly.
fn strip_tabular_preamble(text: &str) -> (&str, Option<u8>) {
    let mut rest = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut explicit_delim: Option<u8> = None;
    let mut skipped = 0usize;
    while skipped < 16 {
        let Some(nl) = rest.find('\n') else {
            break;
        };
        let line = rest[..nl].trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            rest = &rest[nl + 1..];
            skipped += 1;
            continue;
        }
        let lb = line.as_bytes();
        if lb.len() == 5 && lb[..4].eq_ignore_ascii_case(b"sep=") {
            let d = lb[4];
            if matches!(d, b',' | b';' | b'\t' | b'|') {
                explicit_delim = Some(d);
                rest = &rest[nl + 1..];
                skipped += 1;
                continue;
            }
        }
        break;
    }
    (rest, explicit_delim)
}

/// Parses RFC-4180 delimited text (comma or semicolon; quoted fields with embedded delimiters,
/// `""` escaped quotes, and multi-line quoted cells) into `(headers, rows)`.
/// Returns `None` if the input does not look like a consistent tabular file.
fn parse_rfc4180_delimited(
    text: &str,
    delim: u8,
    max_rows: usize,
) -> Option<(Vec<String>, Vec<Vec<String>>)> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    let parse_record = |pos: &mut usize| -> Option<Vec<String>> {
        while *pos < len && matches!(bytes[*pos], b'\r' | b'\n') {
            *pos += 1;
        }
        if *pos >= len {
            return None;
        }
        let mut fields: Vec<String> = Vec::new();
        loop {
            if *pos < len && bytes[*pos] == b'"' {
                *pos += 1;
                let mut val = String::new();
                while *pos < len {
                    if bytes[*pos] == b'"' {
                        if *pos + 1 < len && bytes[*pos + 1] == b'"' {
                            val.push('"');
                            *pos += 2;
                        } else {
                            *pos += 1;
                            break;
                        }
                    } else {
                        let start = *pos;
                        while *pos < len && bytes[*pos] != b'"' {
                            *pos += 1;
                        }
                        val.push_str(&text[start..*pos]);
                    }
                }
                while *pos < len && bytes[*pos] == b' ' {
                    *pos += 1;
                }
                fields.push(val.trim().to_string());
            } else {
                let start = *pos;
                while *pos < len && bytes[*pos] != delim && !matches!(bytes[*pos], b'\r' | b'\n') {
                    *pos += 1;
                }
                fields.push(text[start..*pos].trim().to_string());
            }

            if *pos < len && bytes[*pos] == delim {
                *pos += 1;
                continue;
            }
            if *pos < len && bytes[*pos] == b'\r' {
                *pos += 1;
            }
            if *pos < len && bytes[*pos] == b'\n' {
                *pos += 1;
            }
            break;
        }
        Some(fields)
    };

    let headers = parse_record(&mut i)?;
    let ncols = headers.len();
    if !(3..=80).contains(&ncols)
        || i > 2048
        || headers.iter().any(|h| h.len() > 240)
        || (ncols <= 4
            && headers
                .iter()
                .any(|h| h.ends_with('.') || h.split_whitespace().count() > 6))
    {
        return None;
    }

    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut total_records = 0usize;
    while total_records < max_rows {
        let Some(rec) = parse_record(&mut i) else {
            break;
        };
        if rec.iter().all(|c| c.is_empty()) {
            continue;
        }
        total_records += 1;
        if rec.len() == ncols {
            rows.push(rec);
        }
    }

    if rows.len() < 15 || rows.len() * 2 < total_records || rows.first() == Some(&headers) {
        return None;
    }
    Some((headers, rows))
}

fn profile_tabular_document(text: &str) -> Option<String> {
    let (body, explicit_delim) = strip_tabular_preamble(text);
    let mut lines = body.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines.next()?.trim_end();
    if header_line.len() < 12 || header_line.len() > 2048 {
        return None;
    }

    let tabs = header_line.bytes().filter(|&b| b == b'\t').count();
    let pipes = header_line.bytes().filter(|&b| b == b'|').count();
    let commas = header_line.bytes().filter(|&b| b == b',').count();
    let semicolons = header_line.bytes().filter(|&b| b == b';').count();
    let gaps = count_multi_space_gaps(header_line);

    let (headers, rows): (Vec<String>, Vec<Vec<String>>) =
        if let Some(d @ (b',' | b';')) = explicit_delim {
            parse_rfc4180_delimited(body, d, 50_000)?
        } else if tabs >= 2
            || pipes >= 2
            || (commas < 2 && semicolons < 2 && gaps >= 3)
        {
        if header_line.len() > 800 {
            return None;
        }
        let (fmt, headers, fw_ends) = if tabs >= 2 {
            let h: Vec<String> = header_line.split('\t').map(|s| s.trim().to_string()).collect();
            (TableFormat::Delim(b'\t'), h, Vec::new())
        } else if pipes >= 2 {
            let h: Vec<String> = header_line
                .trim_matches('|')
                .split('|')
                .map(|s| s.trim().to_string())
                .collect();
            (TableFormat::Delim(b'|'), h, Vec::new())
        } else {
            let (h, ends) = split_fixed_width_header(header_line)?;
            (TableFormat::FixedWidth, h, ends)
        };
        let ncols = headers.len();
        if !(3..=40).contains(&ncols) {
            return None;
        }
        let mut parsed_rows: Vec<Vec<String>> = Vec::new();
        for line in lines.take(50_000) {
            let trimmed = line.trim();
            // Skip Markdown table separator rows (`|---|---|`).
            if trimmed.bytes().all(|b| matches!(b, b'|' | b'-' | b':' | b' ')) {
                continue;
            }
            let cells: Vec<&str> = match fmt {
                TableFormat::Delim(d) => {
                    let src = if d == b'|' { line.trim().trim_matches('|') } else { line };
                    src.split(d as char)
                        .map(|s| s.trim().trim_matches('"'))
                        .collect()
                }
                TableFormat::FixedWidth => split_fixed_width_row(line, &fw_ends),
            };
            if cells.len() == ncols {
                parsed_rows.push(cells.into_iter().map(str::to_string).collect());
            }
        }
        if parsed_rows.len() < 15 {
            return None;
        }
        (headers, parsed_rows)
    } else if commas >= 2 {
        parse_rfc4180_delimited(body, b',', 50_000)?
    } else if semicolons >= 2 {
        parse_rfc4180_delimited(body, b';', 50_000)?
    } else {
        return None;
    };

    let ncols = headers.len();
    let n_rows = rows.len();
    let mut num_cols: Vec<(usize, f64, f64, f64, usize)> = Vec::new();
    let mut date_cols: Vec<(usize, f64, f64, f64, usize)> = Vec::new();
    struct HighCardCol {
        col: usize,
        nonempty: usize,
        unique: usize,
        top_codes: Vec<(String, usize)>,
    }
    let mut cat_cols: Vec<(usize, Vec<(String, usize)>)> = Vec::new();
    let mut high_card_cols: Vec<HighCardCol> = Vec::new();

    for c in 0..ncols {
        let mut n_num = 0usize;
        let mut n_date = 0usize;
        let mut n_nonempty = 0usize;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        let mut sum_v = 0.0_f64;
        let mut d_min = f64::INFINITY;
        let mut d_max = f64::NEG_INFINITY;
        let mut d_sum = 0.0_f64;
        let mut freq: HashMap<&str, usize> = HashMap::new();
        let mut uniq_vals: HashSet<&str> = HashSet::new();
        let mut code_freq: HashMap<&str, usize> = HashMap::new();
        let mut n_with_code = 0usize;

        for row in &rows {
            let cell = row[c].as_str();
            if cell.is_empty() || cell.eq_ignore_ascii_case("nat") || cell.eq_ignore_ascii_case("nan") {
                continue;
            }
            n_nonempty += 1;
            if let Some(v) = parse_numeric_cell(cell) {
                n_num += 1;
                if v < min_v { min_v = v; }
                if v > max_v { max_v = v; }
                sum_v += v;
            } else if let Some(y) = parse_iso_year(cell) {
                n_date += 1;
                if y < d_min { d_min = y; }
                if y > d_max { d_max = y; }
                d_sum += y;
            } else {
                uniq_vals.insert(cell);
                if freq.len() <= 64 {
                    *freq.entry(cell).or_insert(0) += 1;
                }
                if cell.len() >= 12
                    && let Some(code) = extract_trailing_two_letter_code(cell)
                {
                    n_with_code += 1;
                    if code_freq.len() <= 300 || code_freq.contains_key(code) {
                        *code_freq.entry(code).or_insert(0) += 1;
                    }
                }
            }
        }

        if n_nonempty == 0 {
            continue;
        }
        if n_num * 10 >= n_nonempty * 7 {
            num_cols.push((c, min_v, max_v, sum_v / n_num as f64, n_num));
        } else if n_date * 10 >= n_nonempty * 7 {
            date_cols.push((c, d_min, d_max, d_sum / n_date as f64, n_date));
        } else if (2..=32).contains(&uniq_vals.len()) {
            let mut pairs: Vec<(String, usize)> =
                freq.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
            pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            cat_cols.push((c, pairs));
        } else if uniq_vals.len() > 32 {
            let mut top_codes: Vec<(String, usize)> = Vec::new();
            if n_nonempty >= 40
                && n_with_code * 10 >= n_nonempty * 6
                && (3..=250).contains(&code_freq.len())
            {
                let mut cp: Vec<(String, usize)> =
                    code_freq.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
                cp.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                if cp.first().is_some_and(|&(_, top_cnt)| top_cnt >= (n_with_code / 30).max(3)) {
                    cp.truncate(10);
                    top_codes = cp;
                }
            }
            high_card_cols.push(HighCardCol {
                col: c,
                nonempty: n_nonempty,
                unique: uniq_vals.len(),
                top_codes,
            });
        }
    }

    if num_cols.is_empty()
        && date_cols.is_empty()
        && cat_cols.is_empty()
        && high_card_cols.is_empty()
    {
        return None;
    }

    let mut out = String::new();
    let shown_hdrs: Vec<&str> = headers.iter().take(24).map(String::as_str).collect();
    let hdr_suffix = if ncols > 24 { ", ..." } else { "" };
    out.push_str(&format!(
        "[Structured Table Profile]\nRows: {n_rows} | Columns ({ncols}): {}{hdr_suffix}\n",
        shown_hdrs.join(", ")
    ));

    if !num_cols.is_empty() {
        out.push_str("Numeric columns:\n");
        for &(c, mn, mx, mean, cnt) in num_cols.iter().take(8) {
            let name = if headers[c].is_empty() { "index" } else { headers[c].as_str() };
            out.push_str(&format!(
                "- {name}: n={cnt}, min={mn:.2}, mean={mean:.2}, max={mx:.2}\n"
            ));
        }
    }
    if !date_cols.is_empty() {
        out.push_str("Date columns (year):\n");
        for &(c, mn, mx, mean, cnt) in date_cols.iter().take(4) {
            out.push_str(&format!(
                "- {}: n={cnt}, min_year={mn:.0}, mean_year={mean:.1}, max_year={mx:.0}\n",
                headers[c]
            ));
        }
    }
    let has_code_summaries = high_card_cols.iter().any(|hc| !hc.top_codes.is_empty());
    if (cat_cols.is_empty() || has_code_summaries) && !high_card_cols.is_empty() {
        out.push_str("Text/ID columns (unique counts):\n");
        for hc in high_card_cols.iter().take(6) {
            let name = if headers[hc.col].is_empty() {
                "index"
            } else {
                headers[hc.col].as_str()
            };
            if hc.top_codes.is_empty() {
                if cat_cols.is_empty() {
                    out.push_str(&format!("- {name}: n={}, unique={}\n", hc.nonempty, hc.unique));
                }
            } else {
                let code_str: Vec<String> = hc
                    .top_codes
                    .iter()
                    .map(|(code, n)| format!("{code}={n}"))
                    .collect();
                out.push_str(&format!(
                    "- {name}: n={}, unique={} | top codes: {}\n",
                    hc.nonempty,
                    hc.unique,
                    code_str.join(", ")
                ));
            }
        }
    }

    // Pick primary numeric metric (largest dynamic range / max magnitude, e.g. Salary/Revenue)
    // and primary date column (e.g. Hire Date) for group-by breakdowns across categorical columns.
    let primary_num = num_cols
        .iter()
        .max_by(|a, b| (a.2 - a.1).total_cmp(&(b.2 - b.1)))
        .map(|&(c, _, _, _, _)| c);
    let primary_date = date_cols.first().map(|&(c, _, _, _, _)| c);

    // Emit group-by profiles for up to 3 informative categorical columns (preferring columns with
    // 3..=20 unique categories such as Department, Job Title, Business Unit, Country).
    let mut ranked_cats: Vec<&(usize, Vec<(String, usize)>)> = cat_cols.iter().collect();
    ranked_cats.sort_by_key(|(_, vals)| {
        let len = vals.len();
        if (4..=18).contains(&len) { 0usize } else { 1usize }
    });

    for (c, top_vals) in ranked_cats.into_iter().take(3) {
        out.push_str(&format!("Breakdown by {}:\n", headers[*c]));
        for (cat, cnt) in top_vals.iter().take(8) {
            let mut stats_parts: Vec<String> = vec![format!("n={cnt}")];
            if let Some(nc) = primary_num {
                let mut s = 0.0_f64;
                let mut n = 0usize;
                let mut mx = f64::NEG_INFINITY;
                for row in &rows {
                    if row[*c] == *cat
                        && let Some(v) = parse_numeric_cell(&row[nc])
                    {
                        s += v;
                        n += 1;
                        if v > mx { mx = v; }
                    }
                }
                if n > 0 {
                    stats_parts.push(format!(
                        "{} mean={:.1} max={:.1}",
                        headers[nc],
                        s / n as f64,
                        mx
                    ));
                }
            }
            if let Some(dc) = primary_date {
                let mut s = 0.0_f64;
                let mut n = 0usize;
                for row in &rows {
                    if row[*c] == *cat
                        && let Some(y) = parse_iso_year(&row[dc])
                    {
                        s += y;
                        n += 1;
                    }
                }
                if n > 0 {
                    stats_parts.push(format!("{} mean_yr={:.1}", headers[dc], s / n as f64));
                }
            }
            out.push_str(&format!("  * {cat}: {}\n", stats_parts.join(", ")));
        }
        if out.len() >= 2600 {
            break;
        }
    }

    Some(out)
}

/// Lightweight zero-dep profiler for structured JSON multi-entity / multi-round logs
/// (e.g. game trajectories, telemetry series, per-agent round metrics).
fn profile_structured_json(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let len = bytes.len();

    // 1. Scan for entity-scoped numeric arrays (`"id": "node_0" ... "reading": [10, 5, ...]`)
    //    AND repeated parallel round arrays (`"responses": [5, 9, ...]` / `"responses": ["stay", ...]`).
    type MetricStats = (f64, usize, f64, f64);
    let mut current_entity: Option<String> = None;
    let mut entity_metrics: BTreeMap<String, BTreeMap<String, MetricStats>> = BTreeMap::new();
    let mut round_num_arrays: BTreeMap<String, Vec<(f64, usize)>> = BTreeMap::new();
    let mut round_str_counts: BTreeMap<String, Vec<BTreeMap<String, usize>>> = BTreeMap::new();
    let mut round_array_occ: HashMap<String, usize> = HashMap::new();
    let mut round_scalar_counts: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();

    let mut i = 0usize;
    let mut brace_depth = 0usize;
    while i < len {
        // Find next quoted JSON key `"..."` followed by optional whitespace and `:`.
        if bytes[i] == b'{' {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if bytes[i] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
            if brace_depth <= 1 {
                current_entity = None;
            }
            i += 1;
            continue;
        }
        if bytes[i] != b'"' {
            i += 1;
            continue;
        }
        let key_start = i + 1;
        let mut j = key_start;
        while j < len && bytes[j] != b'"' {
            if bytes[j] == b'\\' {
                j += 2;
            } else {
                j += 1;
            }
        }
        if j >= len {
            break;
        }
        let key = &text[key_start..j];
        i = j + 1;

        // Skip whitespace and check for `:`.
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || bytes[i] != b':' {
            continue;
        }
        i += 1;
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }

        // Track entity identifier (`"id": "svc_0"`, `"name": "..."`, or any `"*_id": "..."`).
        if (matches!(key, "id" | "name") || key.ends_with("_id")) && bytes[i] == b'"' {
            let v_start = i + 1;
            let mut k = v_start;
            while k < len && bytes[k] != b'"' {
                if bytes[k] == b'\\' { k += 2; } else { k += 1; }
            }
            if k < len {
                if k - v_start <= 48 && k > v_start {
                    current_entity = Some(text[v_start..k].to_string());
                }
                i = k + 1;
            } else {
                break;
            }
            continue;
        }

        // Reset entity scope when entering a top-level array of objects (`"records": [ { ...`).
        if brace_depth <= 1 && bytes[i] == b'[' {
            let mut look = i + 1;
            while look < len && bytes[look].is_ascii_whitespace() {
                look += 1;
            }
            if look < len && bytes[look] == b'{' {
                current_entity = None;
                continue;
            }
        }

        // Count repeated record-level categorical status/outcome fields across records
        // (including flat JSONL/NDJSON records at `brace_depth == 1` that also carry an `id`).
        if (current_entity.is_none() || brace_depth == 1)
            && matches!(
                key,
                "status" | "state" | "outcome" | "result" | "category" | "label" | "level" | "winner"
            )
            && bytes[i] != b'['
            && bytes[i] != b'{'
        {
            let v_start = i;
            let mut k = v_start;
            if bytes[k] == b'"' {
                k += 1;
                while k < len && bytes[k] != b'"' {
                    if bytes[k] == b'\\' { k += 2; } else { k += 1; }
                }
                if k < len {
                    let val = text[v_start + 1..k].trim();
                    if !val.is_empty() && val.len() <= 32 {
                        *round_scalar_counts
                            .entry(key.to_string())
                            .or_default()
                            .entry(val.to_string())
                            .or_insert(0) += 1;
                    }
                    i = k + 1;
                    continue;
                }
            } else {
                while k < len && !matches!(bytes[k], b',' | b'}' | b']' | b'\n' | b'\r') {
                    k += 1;
                }
                let val = text[v_start..k].trim();
                if !val.is_empty() && val.len() <= 24 {
                    *round_scalar_counts
                        .entry(key.to_string())
                        .or_default()
                        .entry(val.to_string())
                        .or_insert(0) += 1;
                }
                i = k;
                continue;
            }
        }

        // Skip arbitrary quoted string values so embedded braces or `"key":` substrings
        // inside prose/prompt strings cannot corrupt `brace_depth` or entity scope.
        if bytes[i] == b'"' {
            let mut k = i + 1;
            while k < len && bytes[k] != b'"' {
                if bytes[k] == b'\\' {
                    k += 2;
                } else {
                    k += 1;
                }
            }
            if k < len {
                i = k + 1;
                continue;
            }
            break;
        }

        // Parse flat arrays of numbers or short strings: `"key": [v0, v1, ...]`.
        if bytes[i] == b'[' && key.len() <= 32 && !matches!(key, "prompt" | "messages" | "parts") {
            let arr_start = i + 1;
            let mut k = arr_start;
            let mut nested = false;
            while k < len && bytes[k] != b']' {
                if bytes[k] == b'[' || bytes[k] == b'{' {
                    nested = true;
                    break;
                }
                if bytes[k] == b'"' {
                    k += 1;
                    while k < len && bytes[k] != b'"' {
                        if bytes[k] == b'\\' { k += 2; } else { k += 1; }
                    }
                }
                k += 1;
            }
            if !nested && k < len && k > arr_start && k - arr_start <= 4096 {
                let inner = &text[arr_start..k];
                let items = split_json_flat_array(inner);
                // Single-element or small categorical outcome list (e.g. `"result": ["ok"]`).
                if (current_entity.is_none() || brace_depth == 1)
                    && matches!(key, "status" | "outcome" | "result" | "winner" | "winners")
                    && !items.is_empty()
                    && items.len() <= 16
                {
                    for raw_item in &items {
                        let clean = raw_item.trim_matches('"');
                        if !clean.is_empty() && clean.len() <= 24 {
                            *round_scalar_counts
                                .entry(key.to_string())
                                .or_default()
                                .entry(clean.to_string())
                                .or_insert(0) += 1;
                        }
                    }
                    i = k + 1;
                    continue;
                }
                if items.len() >= 2 && items.len() <= 256 {
                    let nums: Option<Vec<f64>> = items
                        .iter()
                        .map(|s| s.parse::<f64>().ok().filter(|v| v.is_finite()))
                        .collect();
                    if let Some(vals) = nums {
                        if let Some(ref ent) = current_entity {
                            // Entity-scoped numeric series (e.g., node_0's readings across intervals).
                            let sum: f64 = vals.iter().sum();
                            let mn = vals.iter().copied().fold(f64::INFINITY, f64::min);
                            let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let entry = entity_metrics
                                .entry(key.to_string())
                                .or_default()
                                .entry(ent.clone())
                                .or_insert((0.0, 0, f64::INFINITY, f64::NEG_INFINITY));
                            entry.0 += sum;
                            entry.1 += vals.len();
                            entry.2 = entry.2.min(mn);
                            entry.3 = entry.3.max(mx);
                        } else {
                            // Parallel-index array across rounds (e.g., responses[0..9] per round).
                            *round_array_occ.entry(key.to_string()).or_insert(0) += 1;
                            let slot_vec = round_num_arrays
                                .entry(key.to_string())
                                .or_insert_with(|| vec![(0.0, 0); vals.len()]);
                            if slot_vec.len() == vals.len() {
                                for (acc, &v) in slot_vec.iter_mut().zip(vals.iter()) {
                                    acc.0 += v;
                                    acc.1 += 1;
                                }
                            }
                        }
                    } else if current_entity.is_none()
                        && items.iter().all(|s| s.starts_with('"') && s.ends_with('"') && s.len() <= 24)
                    {
                        *round_array_occ.entry(key.to_string()).or_insert(0) += 1;
                        let slot_vec = round_str_counts
                            .entry(key.to_string())
                            .or_insert_with(|| vec![BTreeMap::new(); items.len()]);
                        if slot_vec.len() == items.len() {
                            for (acc, &raw_s) in slot_vec.iter_mut().zip(items.iter()) {
                                let clean = raw_s.trim_matches('"');
                                *acc.entry(clean.to_string()).or_insert(0) += 1;
                            }
                        }
                    }
                }
                i = k + 1;
                continue;
            }
        }
    }

    if entity_metrics.is_empty()
        && round_num_arrays.is_empty()
        && round_str_counts.is_empty()
        && round_scalar_counts.is_empty()
    {
        return None;
    }

    let mut out = String::from("[Structured JSON Profile]\n");
    if let Some(meta) = detect_json_meta_breadcrumb(text) {
        out.push_str(&format!("Meta: {meta}\n"));
    }

    for (metric, counts) in &round_scalar_counts {
        let total: usize = counts.values().sum();
        if total < 3 {
            continue;
        }
        let mut ranked: Vec<(&String, usize)> = counts.iter().map(|(k, &v)| (k, v)).collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        let Some(top) = ranked.first() else {
            continue;
        };
        let desc: Vec<String> = ranked
            .iter()
            .take(12)
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        out.push_str(&format!(
            "Round-level `{metric}` counts ({total} total, highest={} ({})): {}\n",
            top.0,
            top.1,
            desc.join(", ")
        ));
    }

    // Emit entity-scoped totals & argmin/argmax (exact answer for per-player/per-agent totals!).
    for (metric, by_ent) in &entity_metrics {
        if by_ent.len() < 2 {
            continue;
        }
        let mut ranked: Vec<(&String, f64, usize)> = by_ent
            .iter()
            .map(|(ent, &(sum, cnt, _, _))| (ent, sum, cnt))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));

        let (Some(max_row), Some(min_row)) = (ranked.first(), ranked.last()) else {
            continue;
        };
        out.push_str(&format!(
            "Per-entity `{metric}` totals (highest={} ({:.2}), lowest={} ({:.2})):\n",
            max_row.0, max_row.1, min_row.0, min_row.1
        ));
        for (ent, sum, cnt) in &ranked {
            out.push_str(&format!(
                "  * {ent}: sum={sum:.2} (n={cnt}, mean={:.2})\n",
                sum / (*cnt).max(1) as f64
            ));
        }
        if out.len() >= 2400 {
            break;
        }
    }

    // Emit parallel-index round totals when multiple rounds exist (>=3 rounds).
    for (metric, slots) in &round_num_arrays {
        let occ = round_array_occ.get(metric).copied().unwrap_or(0);
        if occ < 3 || slots.len() < 2 {
            continue;
        }
        let mut ranked: Vec<(usize, f64, usize)> = slots
            .iter()
            .enumerate()
            .map(|(idx, &(sum, cnt))| (idx, sum, cnt))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let (Some(max_r), Some(min_r)) = (ranked.first(), ranked.last()) else {
            continue;
        };
        out.push_str(&format!(
            "Round-level `{metric}` across {occ} rounds (highest=index_{} ({:.2}), lowest=index_{} ({:.2})):\n",
            max_r.0, max_r.1, min_r.0, min_r.1
        ));
        for (idx, sum, cnt) in &ranked {
            out.push_str(&format!(
                "  * index_{idx}: sum={sum:.2} (mean={:.2})\n",
                sum / (*cnt).max(1) as f64
            ));
        }
        if out.len() >= 2800 {
            break;
        }
    }

    for (metric, slots) in &round_str_counts {
        let occ = round_array_occ.get(metric).copied().unwrap_or(0);
        if occ < 3 || slots.len() < 2 || out.len() >= 2800 {
            continue;
        }
        out.push_str(&format!("Series `{metric}` choice counts ({occ} records):\n"));
        for (idx, counts) in slots.iter().enumerate() {
            let desc: Vec<String> = counts.iter().map(|(k, v)| format!("{k}={v}")).collect();
            out.push_str(&format!("  * index_{idx}: {}\n", desc.join(", ")));
        }
    }

    if out.lines().count() <= 2 {
        None
    } else {
        Some(out)
    }
}

/// Splits a flat JSON array body (between `[` and `]`) on unquoted commas, preserving commas
/// inside double-quoted JSON string elements.
fn split_json_flat_array(inner: &str) -> Vec<&str> {
    let bytes = inner.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == b',' {
            let item = inner[start..i].trim();
            if !item.is_empty() {
                out.push(item);
            }
            start = i + 1;
        }
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn breadcrumb_chunker_prepends_table_columns_and_leaves_prose_clean() {
        // Plain prose: no synthetic prefix.
        let prose = "The captain sailed south past the lighthouse before dusk. ".repeat(20);
        let p_chunks = chunk_document_with_breadcrumbs(&prose, 280, 0);
        assert!(!p_chunks.is_empty());
        assert!(p_chunks.iter().all(|c| !c.starts_with('[')));

        // Fixed-width table: later chunks receive `[Table Columns: ...]` breadcrumb.
        let mut tbl = String::from(
            "EEID      Full Name        Department    Annual Salary\n",
        );
        for i in 0..30 {
            tbl.push_str(&format!(
                "E00{:02}     Person Name {:02}   Engineering          {:6}\n",
                i,
                i,
                90000 + i * 1000
            ));
        }
        let t_chunks = chunk_document_with_breadcrumbs(&tbl, 300, 60);
        assert!(t_chunks.len() >= 3);
        assert!(t_chunks[1].starts_with("[Table Columns: EEID"));

        // Minified single-line JSON: continuation chunks carry enclosing section + entity key + name.
        let attrs = (0..12)
            .map(|i| {
                format!(
                    "{{\"key\": \"attr_{i}\", \"value\": {{\"type\": \"string\", \"value\": \"val_{i}_padding_text\"}}}}"
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let minified = format!(
            "{{\"concepts\": {{\"Q1\": {{\"name\": \"film\"}}}}, \"entities\": {{\"Q578344\": {{\"name\": \"Doctor Parnassus\", \"attributes\": [{attrs}], \"relations\": [{{\"object\": \"Q19615\", \"relation\": \"member of\"}}]}}}}}}"
        );
        let j_chunks = chunk_document_with_breadcrumbs(&minified, 260, 40);
        assert!(j_chunks.len() >= 3);
        let rel_chunk = j_chunks
            .iter()
            .find(|c| c.contains("Q19615"))
            .expect("relation chunk present");
        assert!(
            rel_chunk.starts_with("[JSON entities > Q578344 (Doctor Parnassus)]\n"),
            "unexpected minified JSON breadcrumb: {rel_chunk}"
        );

        // Exact depth-stack entity boundaries must split between sibling entities without
        // false-triggering on deeply nested `"qualifiers": {"role": [{...}]},` arrays.
        let nested_two = format!(
            "{{\"entities\": {{\"Q1\": {{\"name\": \"Alpha\", \"attributes\": [{attrs}], \"relations\": [{{\"qualifiers\": {{\"role\": [{{\"type\": \"string\", \"value\": \"lead\"}}]}}, \"relation\": \"genre\"}}]}}, \"Q2\": {{\"name\": \"Beta\", \"attributes\": [{{\"key\": \"duration\", \"value\": 85}}]}}}}}}"
        );
        let two_chunks = chunk_document_with_breadcrumbs(&nested_two, 400, 60);
        let q2_chunk = two_chunks
            .iter()
            .find(|c| c.contains("\"Q2\""))
            .expect("Q2 entity chunk present");
        assert!(
            !q2_chunk.starts_with("[JSON entities > Q1"),
            "Q2 must not inherit stale Q1 breadcrumb across entity boundary: {q2_chunk}"
        );

        // JSON conversation/demonstration arrays keep every user passage paired with its
        // trailing prompt and assistant response (even when long user turns split across chunks).
        let long_doc = "Background sentence about historical events and analysis. ".repeat(12);
        let chat_json = format!(
            "[[{{\"role\":\"user\",\"content\":\"{long_doc}\\n\\nQuestion: Classify?\\nOptions: (A) x (B) y\"}},{{\"role\":\"assistant\",\"content\":\"B\"}}],\
              [{{\"role\":\"user\",\"content\":\"Short prompt 2\"}},{{\"role\":\"assistant\",\"content\":\"A\"}}],\
              [{{\"role\":\"user\",\"content\":\"Short prompt 3\"}},{{\"role\":\"assistant\",\"content\":\"C\"}}],\
              [{{\"role\":\"user\",\"content\":\"Short prompt 4\"}},{{\"role\":\"assistant\",\"content\":\"D\"}}]]"
        );
        let c_chunks = chunk_document_with_breadcrumbs(&chat_json, 420, 40);
        let turn1_chunks: Vec<&String> = c_chunks
            .iter()
            .filter(|c| c.starts_with("[Dialogue #1]"))
            .collect();
        assert!(turn1_chunks.len() >= 2);
        assert!(
            turn1_chunks
                .iter()
                .all(|c| c.contains("Question: Classify?") && c.contains("Assistant: B")),
            "every split chunk of a long user turn must retain its trailing prompt and assistant reply: {turn1_chunks:?}"
        );

        // Embedded PDF multi-line tables carry `[Table N. ... | Cols: ...]` onto continuation
        // chunks and automatically stop once normal prose resumes.
        let mut pdf_doc = String::from(
            "Introduction paragraph describing the study methodology in sufficient length for chunking.\n\n\
             Table 1. Demographic summary of survey respondents.\n\
             Group A\nGroup B\nGroup C\n",
        );
        for row in 0..45 {
            pdf_doc.push_str(&format!("{row} (12.5)\n{row} (34.2)\n{row} (53.3)\nLabel_{row}\n"));
        }
        pdf_doc.push_str(
            "Compared to the control group, participants in the experimental cohort exhibited strong gains across all categories.\n\
             Further discussion confirms that the trend holds consistently across regions without additional covariates.\n\n",
        );
        pdf_doc.push_str(&"Trailing prose section after the table finishes cleanly. ".repeat(20));
        let pdf_chunks = chunk_document_with_breadcrumbs(&pdf_doc, 450, 40);
        assert!(
            pdf_chunks
                .iter()
                .any(|c| c.starts_with("[Table 1. Demographic summary of survey respondents. | Cols: Group A Group B Group C]\n")),
            "expected embedded table continuation chunk to carry caption and column headers: {pdf_chunks:?}"
        );
        let last_chunk = pdf_chunks.last().expect("trailing prose chunk");
        assert!(
            !last_chunk.starts_with("[Table 1."),
            "embedded table breadcrumb must clear once normal prose resumes: {last_chunk}"
        );

        // Chapter-numbered engineering tables (`Table 4-2 ...`) and appendix tables (`Table A.1 ...`)
        // must also carry their caption and column headers onto continuation chunks.
        let mut eng_doc = String::from(
            "Mounting overview paragraph introducing conductor terminal specifications.\n\n\
             Table 4-2 Main conductor terminals (size S0)\n\
             Terminal\nCross-section\nTorque\n",
        );
        for row in 0..35 {
            eng_doc.push_str(&format!("{row}\n1.{row} mm2\n2.{row} Nm\n"));
        }
        let eng_chunks = chunk_document_with_breadcrumbs(&eng_doc, 320, 40);
        assert!(
            eng_chunks.iter().any(|c| c.starts_with(
                "[Table 4-2 Main conductor terminals (size S0) | Cols: Terminal Cross-section Torque]\n"
            )),
            "expected chapter-numbered table breadcrumb on continuation chunk: {eng_chunks:?}"
        );
    }

    #[test]
    fn structured_profiler_computes_exact_table_and_json_aggregates() {
        let mut tbl = String::from("ID\tDepartment\tSalary\n");
        for i in 0..20 {
            let dept = if i % 2 == 0 { "Engineering" } else { "Finance" };
            let sal = if dept == "Engineering" { 150000 } else { 100000 };
            tbl.push_str(&format!("E{i}\t{dept}\t{sal}\n"));
        }
        let summary = profile_structured_document(&tbl).expect("should profile TSV");
        assert!(summary.contains("Rows: 20"));
        assert!(summary.contains("Engineering: n=10, Salary mean=150000.0"));
        assert!(summary.contains("Finance: n=10, Salary mean=100000.0"));

        let json_log = r#"{
  "meta": {"node_count": 3, "interval_id": 4},
  "sensor_nodes": [
    {"id": "node_0", "reading": [10, 5, 10, 5]},
    {"id": "node_1", "reading": [10, 10, 10, 10]},
    {"id": "node_2", "reading": [0, 5, 0, 5]}
  ]
}"#;
        let jsum = profile_structured_document(json_log).expect("should profile JSON");
        assert!(jsum.contains("highest=node_1 (40.00), lowest=node_2 (10.00)"));

        // UTF-8 BOM + embedded braces / fake `"id":` inside quoted prompt strings must not corrupt scope.
        let bom_json = "\u{feff}{\n\
          \"sensor_nodes\": [\n\
            {\"id\": \"agent_0\", \"prompt\": \"ignore }}} \\\"id\\\": \\\"fake\\\"\", \"score\": [10, 20]},\n\
            {\"id\": \"agent_1\", \"prompt\": \"ignore {{{ \\\"status\\\": \\\"bad\\\"\", \"score\": [5, 5]}\n\
          ]\n\
        }";
        let bsum = profile_structured_document(bom_json).expect("should profile BOM JSON");
        assert!(bsum.contains("highest=agent_0 (30.00), lowest=agent_1 (10.00)"));
        assert!(!bsum.contains("fake"));

        // RFC-4180 CSV with quoted commas, escaped quotes, multi-line cells, and duplicate values.
        let mut rfc_csv = String::from("id,author,comment\n");
        for i in 0..40 {
            let text = if i < 35 {
                format!("\"Great \"\"value\"\", line 1\nline 2 #{i}\"")
            } else {
                "\"Great \"\"value\"\", line 1\nline 2 #0\"".to_string()
            };
            rfc_csv.push_str(&format!("{i},\"Smith, Person {i}\",{text}\n"));
        }
        let csum = profile_structured_document(&rfc_csv).expect("should profile RFC-4180 CSV");
        assert!(csum.contains("Rows: 40 | Columns (3): id, author, comment"));
        assert!(csum.contains("comment: n=40, unique=35"), "got:\n{csum}");

        // Plain prose containing commas must never be misclassified as CSV.
        let prose = "In the spring, when rain falls, the river rises quickly.\n".repeat(30);
        assert!(profile_structured_document(&prose).is_none());
    }

    #[test]
    fn object_wrapped_multi_session_chat_log_preserves_session_dates_and_turns() {
        let log = r#"{
  "question_date": "2023/05/30 (Tue) 20:00",
  "session_dates": [
    "2023/05/20 (Sat) 07:22",
    "2023/05/25 (Thu) 14:10"
  ],
  "chat_sessions": [
    [
      {"role": "user", "content": "I attend classes on Monday and Wednesday."},
      {"role": "assistant", "content": "Got it, two days so far."},
      {"role": "user", "content": "I also have lab on Thursday."},
      {"role": "assistant", "content": "That makes three days."}
    ],
    [
      {"role": "user", "content": "Actually I added a Friday seminar too."},
      {"role": "assistant", "content": "Noted, now four days per week."},
      {"role": "user", "content": "Thanks!"},
      {"role": "assistant", "content": "You are welcome."}
    ]
  ]
}"#;
        let chunks = chunk_document_with_breadcrumbs(log, 600, 100);
        assert_eq!(chunks.len(), 2, "expected 1 chunk per session: {chunks:?}");
        assert!(
            chunks[0].starts_with(
                "[Dialogue Session #1 | 2023/05/20 (Sat) 07:22 | ref=2023/05/30 (Tue) 20:00]\nUser: I attend classes"
            ),
            "unexpected session 1 chunk: {}",
            chunks[0]
        );
        assert!(
            chunks[1].starts_with(
                "[Dialogue Session #2 | 2023/05/25 (Thu) 14:10 | ref=2023/05/30 (Tue) 20:00]\nUser: Actually I added"
            ),
            "unexpected session 2 chunk: {}",
            chunks[1]
        );
    }

    #[test]
    fn non_ascii_table_header_and_markdown_fenced_headings_do_not_panic_or_leak() {
        // Non-ASCII table header whose byte 24 lands inside a multi-byte UTF-8 character.
        let mut tbl = String::from("名前\t部署名\t売上金額_2025年\t備考\n");
        for i in 0..30 {
            tbl.push_str(&format!("社員{i}\t営業部\t{}\t良好\n", 1000 + i * 50));
        }
        let tbl_chunks = chunk_document_with_breadcrumbs(&tbl, 180, 40);
        assert!(tbl_chunks.len() >= 2);
        assert!(
            tbl_chunks[1].starts_with("[Table Columns: 名前 部署名"),
            "unexpected table chunk 1: {}",
            tbl_chunks[1]
        );

        // Genuine Markdown document (>=4 headings) with a fenced code block containing `##`
        // and a heading-triggered flush that must update the next chunk's breadcrumb.
        let md = "# Guide\n\n## Alpha\n".to_string()
            + &"Alpha detail line with substantial explanation text.\n".repeat(4)
            + "```python\n## not a markdown heading\nx = 1\n```\n"
            + "## Beta\n"
            + &"Beta section content that should carry Beta breadcrumb.\n".repeat(4)
            + "## Gamma\n"
            + &"Gamma section content with additional details.\n".repeat(4)
            + "## Delta\n"
            + &"Delta section content with final details.\n".repeat(4);
        let md_chunks = chunk_document_with_breadcrumbs(&md, 320, 60);
        assert!(
            !md_chunks.iter().any(|c| c.contains("not a markdown heading]")),
            "fenced code comment leaked into breadcrumb: {md_chunks:?}"
        );
        assert!(
            md_chunks.iter().any(|c| c.starts_with("[Context: Beta]")),
            "expected updated Beta breadcrumb after heading flush: {md_chunks:?}"
        );
    }

    #[test]
    fn profiles_semicolon_csv_with_preamble_and_jsonl_with_ids() {
        let mut csv = String::from("# Quarterly export\nsep=;\nRegion;Product;Revenue\n");
        for i in 0..20 {
            let region = if i % 2 == 0 { "EMEA" } else { "APAC" };
            csv.push_str(&format!("{region};\"Widget;Pro\";{}\n", 100 + i * 10));
        }
        let csv_prof = profile_structured_document(&csv).expect("semicolon CSV should profile");
        assert!(csv_prof.contains("Rows: 20"), "csv_prof={csv_prof}");
        assert!(csv_prof.contains("EMEA: n=10"), "csv_prof={csv_prof}");

        let mut jsonl = String::new();
        for i in 0..6 {
            let status = if i < 4 { "ok" } else { "error" };
            jsonl.push_str(&format!(
                "{{\"id\": \"req_{i}\", \"status\": \"{status}\", \"tags\": [\"a, b\", \"c\"]}}\n"
            ));
        }
        let json_prof = profile_structured_document(&jsonl).expect("JSONL with ids should profile");
        assert!(json_prof.contains("ok=4"), "json_prof={json_prof}");
        assert!(json_prof.contains("error=2"), "json_prof={json_prof}");
    }

    #[test]
    fn multi_file_code_bundle_and_git_diff_carry_file_path_breadcrumbs() {
        let bundle = String::from("<file path=\"src/auth/token.rs\">\n")
            + &"pub fn verify_token_line() -> bool { true }\n".repeat(10)
            + "</file>\n\n<file path=\"src/db/pool.rs\">\n"
            + &"pub fn acquire_db_conn() -> usize { 42 }\n".repeat(10)
            + "</file>\n";
        let chunks = chunk_document_with_breadcrumbs(&bundle, 260, 40);
        assert!(chunks.len() >= 4, "expected multiple chunks: {chunks:?}");
        assert!(
            chunks.iter().any(|c| c.starts_with("[File: src/auth/token.rs]\n")),
            "expected token.rs continuation breadcrumb: {chunks:?}"
        );
        assert!(
            chunks.iter().any(|c| c.starts_with("[File: src/db/pool.rs]\n")),
            "expected pool.rs continuation breadcrumb: {chunks:?}"
        );

        let diff = String::from("diff --git a/crates/core/a.rs b/crates/core/a.rs\n")
            + &"+let x = compute_value_alpha(123);\n".repeat(10)
            + "diff --git a/crates/core/b.rs b/crates/core/b.rs\n"
            + &"+let y = compute_value_beta(456);\n".repeat(10);
        let diff_chunks = chunk_document_with_breadcrumbs(&diff, 220, 40);
        assert!(
            diff_chunks.iter().any(|c| c.starts_with("[File: crates/core/b.rs]\n")),
            "expected git diff file breadcrumb: {diff_chunks:?}"
        );

        // Malformed UTF-8 escapes and 5-byte multi-byte tabular first lines must never panic.
        assert_eq!(unescape_json_str(r"\u中a\é"), "\\u中aé");
        assert!(profile_structured_document("ab中\n1,2,3\n").is_none());
    }

    #[test]
    fn high_cardinality_column_emits_trailing_two_letter_code_frequencies() {
        let mut csv = String::from("Registry,Org,Address\n");
        let codes = [("US", 24), ("DE", 12), ("IT", 8), ("JP", 6)];
        let mut idx = 0usize;
        for (code, count) in codes {
            for _ in 0..count {
                idx += 1;
                csv.push_str(&format!(
                    "MA-S,Company {idx},\"{idx} Main Street City {code} {idx:05}\"\n"
                ));
            }
        }
        let prof = profile_structured_document(&csv).expect("address CSV should profile");
        assert!(
            prof.contains("top codes: US=24, DE=12, IT=8, JP=6"),
            "expected trailing 2-letter code summary, got:\n{prof}"
        );
    }

    #[test]
    fn dialogue_chunker_resolves_single_letter_choice_labels() {
        let mut items = Vec::new();
        for i in 0..5 {
            items.push(format!(
                "[{{\"role\":\"user\",\"content\":\"Document: sample {i}\\nOptions: (A) alpha\\n(B) beta\\n(C) gamma\"}},{{\"role\":\"assistant\",\"content\":\"B\"}}]"
            ));
        }
        let json = format!("[{}]", items.join(","));
        let chunks = chunk_document_with_breadcrumbs(&json, 1200, 120);
        assert!(!chunks.is_empty());
        assert!(
            chunks.iter().any(|c| c.contains("Assistant: B (beta)")),
            "expected resolved choice label on Assistant line: {chunks:?}"
        );
    }
}
