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

use std::collections::{BTreeMap, HashMap};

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

    // Detect document-wide static framing (table column header or JSON root metadata).
    let lines_all: Vec<&str> = text.lines().collect();
    let table_header: Option<String> = detect_table_header_line(&lines_all);
    let json_meta: Option<String> = if table_header.is_none() {
        detect_json_meta_breadcrumb(text)
    } else {
        None
    };

    let mut out: Vec<String> = Vec::new();
    let mut cur_lines: Vec<String> = Vec::new();
    let mut cur_len = 0usize;

    // Rolling structural breadcrumbs tracked as we scan through the document.
    let mut active_file: Option<String> = None;
    let mut active_section: Option<String> = None;
    let mut active_symbol: Option<String> = None;
    let mut active_json_key: Option<String> = None;
    let mut chunk_breadcrumb: Option<String> = None;

    let build_breadcrumb = |table_hdr: &Option<String>,
                            jmeta: &Option<String>,
                            jkey: &Option<String>,
                            file: &Option<String>,
                            sec: &Option<String>,
                            sym: &Option<String>|
     -> Option<String> {
        if let Some(h) = table_hdr {
            return Some(format!("[Table Columns: {h}]"));
        }
        if let Some(jm) = jmeta {
            return match jkey {
                Some(k) => Some(format!("[JSON {jm} | section: {k}]")),
                None => Some(format!("[JSON {jm}]")),
            };
        }
        let mut parts: Vec<&str> = Vec::new();
        if let Some(f) = file {
            parts.push(f.as_str());
        }
        if let Some(s) = sec {
            parts.push(s.as_str());
        }
        if let Some(y) = sym {
            parts.push(y.as_str());
        }
        if parts.is_empty() {
            None
        } else {
            Some(format!("[Context: {}]", parts.join(" > ")))
        }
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
                .is_some_and(|h| !h.is_empty() && first_line.starts_with(&h[..h.len().min(24)]));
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
    for raw_line in &lines_all {
        let line = raw_line.trim_end();
        let trimmed = line.trim();

        if trimmed.is_empty() {
            blank_run += 1;
            if blank_run == 1 && !cur_lines.is_empty() && cur_len >= max_chars * 2 / 3 {
                flush_with_overlap(&mut cur_lines, &mut cur_len, &chunk_breadcrumb, &mut out);
                chunk_breadcrumb = build_breadcrumb(
                    &table_header,
                    &json_meta,
                    &active_json_key,
                    &active_file,
                    &active_section,
                    &active_symbol,
                );
            }
            continue;
        }
        blank_run = 0;

        // Detect structural boundaries and flush cleanly before a new file or major heading.
        let is_file_marker = update_file_marker(trimmed, &mut active_file);
        if is_file_marker {
            active_symbol = None;
            active_section = None;
            if !cur_lines.is_empty() && cur_len >= max_chars / 4 {
                flush_with_overlap(&mut cur_lines, &mut cur_len, &chunk_breadcrumb, &mut out);
                cur_lines.clear();
                cur_len = 0;
            }
        } else if json_meta.is_some() {
            update_json_section_key(line, &mut active_json_key);
        } else if table_header.is_none() {
            let is_heading = update_heading_marker(trimmed, &mut active_section);
            if is_heading {
                active_symbol = None;
                if !cur_lines.is_empty() && cur_len >= max_chars / 2 {
                    flush_with_overlap(&mut cur_lines, &mut cur_len, &chunk_breadcrumb, &mut out);
                }
            } else {
                update_code_symbol(line, &mut active_symbol);
            }
        }

        if cur_lines.is_empty() {
            chunk_breadcrumb = build_breadcrumb(
                &table_header,
                &json_meta,
                &active_json_key,
                &active_file,
                &active_section,
                &active_symbol,
            );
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
            let cur_bc = build_breadcrumb(
                &table_header,
                &json_meta,
                &active_json_key,
                &active_file,
                &active_section,
                &active_symbol,
            );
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
            chunk_breadcrumb = build_breadcrumb(
                &table_header,
                &json_meta,
                &active_json_key,
                &active_file,
                &active_section,
                &active_symbol,
            );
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

fn update_json_section_key(line: &str, active_key: &mut Option<String>) {
    // Track top-level collection keys (`  "records": [`) or entity ids (`    "id": "svc_0"`).
    let indent = line.bytes().take_while(|&b| b == b' ').count();
    let trimmed = line.trim().trim_end_matches(',');
    if indent <= 2
        && let Some((k, v)) = trimmed.split_once(':')
        && (v.trim().starts_with('[') || v.trim().starts_with('{'))
    {
        let k = k.trim().trim_matches('"');
        if !k.is_empty() && k.len() <= 40 {
            *active_key = Some(k.to_string());
        }
    } else if let Some((k, v)) = trimmed.split_once(':') {
        let k = k.trim().trim_matches('"');
        if (matches!(k, "id" | "name") || k.ends_with("_id")) && v.trim().starts_with('"') {
            let id_val = v.trim().trim_matches('"');
            if !id_val.is_empty() && id_val.len() <= 40 {
                *active_key = Some(id_val.to_string());
            }
        }
    }
}

fn update_file_marker(trimmed: &str, active_file: &mut Option<String>) -> bool {
    for prefix in [
        "# File:",
        "// File:",
        "File:",
        "FILE:",
        "Path:",
        "=== ",
        "--- File:",
        "<file ",
        "```file:",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let cleaned = rest
                .trim()
                .trim_end_matches("===")
                .trim_end_matches("---")
                .trim_end_matches('>')
                .trim();
            if !cleaned.is_empty() && cleaned.len() <= 120 {
                *active_file = Some(compact_slice(cleaned, 80));
                return true;
            }
        }
    }
    false
}

fn update_heading_marker(trimmed: &str, active_section: &mut Option<String>) -> bool {
    if (trimmed.starts_with("# ")
        || trimmed.starts_with("## ")
        || trimmed.starts_with("### "))
        && trimmed.len() <= 120
    {
        let clean = trimmed.trim_start_matches('#').trim();
        if !clean.is_empty() {
            *active_section = Some(compact_slice(clean, 80));
            return true;
        }
    }
    false
}

fn update_code_symbol(line: &str, active_symbol: &mut Option<String>) {
    // Only capture unindented or lightly indented top-level definitions.
    let indent = line.bytes().take_while(|&b| b == b' ').count();
    if indent > 4 {
        return;
    }
    let trimmed = line.trim();
    for kw in [
        "pub fn ",
        "pub async fn ",
        "fn ",
        "async fn ",
        "pub struct ",
        "struct ",
        "impl ",
        "class ",
        "def ",
        "async def ",
        "function ",
        "export function ",
        "export class ",
    ] {
        if trimmed.starts_with(kw) && trimmed.len() <= 140 {
            let sig = trimmed
                .split(['{', ':'])
                .next()
                .unwrap_or(trimmed)
                .trim();
            if !sig.is_empty() {
                *active_symbol = Some(compact_slice(sig, 72));
            }
            return;
        }
    }
}

// ============================================================================
// Zero-dependency structured-data auto-profiler (tables + JSON logs)
// ============================================================================

/// Scans a long structured document (CSV/TSV/pipe/fixed-width table or JSON multi-entity /
/// multi-round log) and returns a compact, exact factual summary suitable for storing as an
/// `is_summary = true` orbital record. Returns `None` for plain prose or code repositories.
pub fn profile_structured_document(text: &str) -> Option<String> {
    let trimmed = text.trim_start();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return profile_structured_json(trimmed);
    }
    profile_tabular_document(text)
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

fn profile_tabular_document(text: &str) -> Option<String> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines.next()?.trim_end();
    if header_line.len() < 12 || header_line.len() > 800 {
        return None;
    }

    let tabs = header_line.bytes().filter(|&b| b == b'\t').count();
    let pipes = header_line.bytes().filter(|&b| b == b'|').count();
    let commas = header_line.bytes().filter(|&b| b == b',').count();
    let gaps = count_multi_space_gaps(header_line);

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
    } else if commas >= 4 {
        let h: Vec<String> = header_line.split(',').map(|s| s.trim().trim_matches('"').to_string()).collect();
        (TableFormat::Delim(b','), h, Vec::new())
    } else if gaps >= 3 {
        let (h, ends) = split_fixed_width_header(header_line)?;
        (TableFormat::FixedWidth, h, ends)
    } else {
        return None;
    };

    let ncols = headers.len();
    if !(3..=40).contains(&ncols) {
        return None;
    }

    // Parse data rows (cap at 50,000 rows for bounded O(N) ingest speed).
    let mut rows: Vec<Vec<String>> = Vec::new();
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
            rows.push(cells.into_iter().map(str::to_string).collect());
        }
    }

    if rows.len() < 15 {
        return None;
    }

    let n_rows = rows.len();
    let mut num_cols: Vec<(usize, f64, f64, f64, usize)> = Vec::new();
    let mut date_cols: Vec<(usize, f64, f64, f64, usize)> = Vec::new();
    let mut cat_cols: Vec<(usize, Vec<(String, usize)>)> = Vec::new();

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
            } else if freq.len() <= 64 {
                *freq.entry(cell).or_insert(0) += 1;
            }
        }

        if n_nonempty == 0 {
            continue;
        }
        if n_num * 10 >= n_nonempty * 7 {
            num_cols.push((c, min_v, max_v, sum_v / n_num as f64, n_num));
        } else if n_date * 10 >= n_nonempty * 7 {
            date_cols.push((c, d_min, d_max, d_sum / n_date as f64, n_date));
        } else if (2..=32).contains(&freq.len()) {
            let mut pairs: Vec<(String, usize)> =
                freq.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
            pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            cat_cols.push((c, pairs));
        }
    }

    let mut out = String::new();
    out.push_str(&format!(
        "[Structured Table Profile]\nRows: {n_rows} | Columns ({ncols}): {}\n",
        headers.join(", ")
    ));

    if !num_cols.is_empty() {
        out.push_str("Numeric columns:\n");
        for &(c, mn, mx, mean, cnt) in num_cols.iter().take(8) {
            out.push_str(&format!(
                "- {}: n={cnt}, min={mn:.2}, mean={mean:.2}, max={mx:.2}\n",
                headers[c]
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

    // 1. Scan for entity-scoped numeric arrays (`"id": "player_0" ... "utility": [10, 5, ...]`)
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
            if k < len && k - v_start <= 48 && k > v_start {
                current_entity = Some(text[v_start..k].to_string());
                i = k + 1;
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

        // Count repeated record-level categorical status/outcome fields across records.
        if current_entity.is_none()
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
                let items: Vec<&str> = inner.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
                // Single-element or small categorical outcome list (e.g. `"result": ["ok"]`).
                if current_entity.is_none()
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
                            // Entity-scoped numeric series (e.g., player_0's utility across rounds).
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
  "meta": {"player_num": 3, "round_id": 4},
  "player_data": [
    {"id": "player_0", "utility": [10, 5, 10, 5]},
    {"id": "player_1", "utility": [10, 10, 10, 10]},
    {"id": "player_2", "utility": [0, 5, 0, 5]}
  ]
}"#;
        let jsum = profile_structured_document(json_log).expect("should profile JSON");
        assert!(jsum.contains("highest=player_1 (40.00), lowest=player_2 (10.00)"));
    }
}
