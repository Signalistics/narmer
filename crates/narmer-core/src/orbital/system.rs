//! System-prompt and `<tools>` schema overflow parsing and compact directory generation.
//!
//! When an agentic harness sends a `system`/`developer` prompt plus `<tools>` JSON schemas
//! exceeding `anchor_cap` (commonly 12K–25K tokens), tokens past `anchor_cap` spill out of
//! `[anchor]` into lossy Tier-1 gist centroids. This module segments that overflow into:
//! - atomic [`ParsedToolSchema`] entries (one per declared tool, never split mid-JSON), and
//! - bounded prose/rule sections split cleanly on markdown headings and paragraphs.

use std::collections::HashSet;

use crate::orbital::gate::extract_content_words;

/// Default maximum character length for each spilled non-tool system instruction section.
pub const DEFAULT_SYSTEM_SECTION_CHARS: usize = 1200;

/// One parsed tool declaration extracted from `<tools>...</tools>` or standalone JSON objects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolSchema {
    /// Exact declared tool identifier (preserving original case, e.g. `bash`, `comfyui_generate`).
    pub name: String,
    /// Concise single-line description extracted from the schema (empty if absent).
    pub description: String,
    /// Verbatim JSON declaration preserved intact for exact KV rehydration.
    pub raw_schema: String,
}

/// Output of segmenting a spilled system/developer preamble into atomic tool schemas and
/// prose instruction sections.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SystemOverflowSplit {
    pub tool_schemas: Vec<ParsedToolSchema>,
    pub system_sections: Vec<String>,
}

/// Segments a spilled system/developer prompt into verbatim per-tool [`ParsedToolSchema`] records
/// and bounded markdown/paragraph instruction sections.
///
/// Handles:
/// - `<tools>...</tools>` blocks containing JSONL (one object per line), pretty-printed JSON
///   objects, or a JSON array `[...]`;
/// - standalone top-level JSON tool objects outside `<tools>` blocks (`{"type":"function",...}`
///   or `{"name":...,"parameters"| "input_schema":...}`);
/// - remaining system instructions split cleanly on markdown headings (`#`, `##`, `###`) and
///   paragraph boundaries up to `max_section_chars`.
pub fn parse_system_overflow(text: &str, max_section_chars: usize) -> SystemOverflowSplit {
    let max_chars = max_section_chars.max(128);
    let mut tool_schemas = Vec::new();
    let mut seen_names: HashSet<String> = HashSet::new();
    let mut remaining_prose = String::with_capacity(text.len());

    // Pass 1: Extract every XML tool wrapper block verbatim (`<tools>`, `<tool_definitions>`,
    // `<functions>`, `<available_tools>`, `<tool_declarations>`, with optional attributes).
    let mut cursor = 0usize;
    while let Some((open_start, content_start, close_tag)) = find_next_tool_xml_open(text, cursor) {
        if let Some(rel_close) = text[content_start..].find(close_tag) {
            let close_start = content_start + rel_close;
            remaining_prose.push_str(&text[cursor..open_start]);
            remaining_prose.push('\n');
            extract_tools_from_slice(
                &text[content_start..close_start],
                &mut tool_schemas,
                &mut seen_names,
            );
            cursor = close_start + close_tag.len();
        } else {
            // Unclosed tool tag: parse through end of string.
            remaining_prose.push_str(&text[cursor..open_start]);
            extract_tools_from_slice(&text[content_start..], &mut tool_schemas, &mut seen_names);
            cursor = text.len();
            break;
        }
    }
    if cursor < text.len() {
        remaining_prose.push_str(&text[cursor..]);
    }

    // Pass 2: Extract any standalone top-level JSON tool declarations in the remaining text.
    let cleaned_prose =
        extract_standalone_json_tools(&remaining_prose, &mut tool_schemas, &mut seen_names);

    // Pass 3: Split non-tool system instructions on markdown headings and paragraphs.
    let system_sections = split_system_sections(&cleaned_prose, max_chars);

    SystemOverflowSplit {
        tool_schemas,
        system_sections,
    }
}

/// Builds a compact one-line-per-tool directory suitable for pinning inside `[anchor]` so the
/// model always sees every declared tool name even when full schemas spill to Tier 2.
pub fn format_tool_directory(schemas: &[ParsedToolSchema], max_chars: usize) -> String {
    if schemas.is_empty() || max_chars < 24 {
        return String::new();
    }
    let mut out = String::from("Available tools:\n");
    for tool in schemas {
        let mut line = String::with_capacity(tool.name.len() + 96);
        line.push_str("- ");
        line.push_str(&tool.name);
        let desc = concise_first_sentence(&tool.description, 96);
        if !desc.is_empty() {
            line.push_str(": ");
            line.push_str(&desc);
        }
        line.push('\n');
        if out.len() + line.len() > max_chars {
            if out.len() == "Available tools:\n".len() {
                // Always fit at least the first tool name if budget is very tight.
                let fallback = format!("- {}\n", tool.name);
                if out.len() + fallback.len() <= max_chars {
                    out.push_str(&fallback);
                }
            }
            break;
        }
        out.push_str(&line);
    }
    out.trim_end().to_string()
}

/// Extracts BM25 content words for a [`ParsedToolSchema`], splitting snake_case, kebab-case,
/// and camelCase identifiers so queries like `"generate comfyui image"` match `comfyui_generate`.
pub fn extract_tool_content_words(name: &str, schema_json: &str) -> Vec<String> {
    let mut words = extract_content_words(schema_json);
    let mut extra = Vec::new();
    let trimmed = name.trim();
    if trimmed.len() >= 2 {
        let lower = trimmed.to_ascii_lowercase();
        // Repeat exact tool name twice so exact-name queries score cleanly above parameter noise.
        extra.push(lower.clone());
        extra.push(lower);
        push_identifier_subtokens(trimmed, &mut extra);
    }
    // Also split sub-tokens from raw snake_case/kebab-case/camelCase identifiers inside schema
    // JSON before lowercasing so camelCase parameter names (e.g. `maxOutputTokens`) are recallable.
    for raw_tok in schema_json.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':' | '/'))) {
        if raw_tok.len() < 3 || raw_tok.len() > 64 {
            continue;
        }
        let has_delim = raw_tok.contains('_') || raw_tok.contains('-');
        let has_camel = raw_tok
            .as_bytes()
            .windows(2)
            .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
        if has_delim || has_camel {
            push_identifier_subtokens(raw_tok, &mut extra);
        }
    }
    words.extend(extra);
    words
}

/// Splits `snake_case`, `kebab-case`, and `camelCase` identifiers into lowercase sub-tokens.
pub(crate) fn push_identifier_subtokens(ident: &str, out: &mut Vec<String>) {
    for part in ident.split(['_', '-', '.', ':', '/']) {
        if part.len() < 2 {
            continue;
        }
        let lower_part = part.to_ascii_lowercase();
        if lower_part != ident.to_ascii_lowercase() {
            out.push(lower_part);
        }
        // Split camelCase / PascalCase transitions (e.g. `readFile` -> `read`, `file`).
        let chars: Vec<char> = part.chars().collect();
        let mut seg_start = 0usize;
        for i in 1..chars.len() {
            let prev = chars[i - 1];
            let cur = chars[i];
            let next_lower = chars.get(i + 1).is_some_and(|c| c.is_ascii_lowercase());
            let boundary = (prev.is_ascii_lowercase() && cur.is_ascii_uppercase())
                || (prev.is_ascii_uppercase() && cur.is_ascii_uppercase() && next_lower)
                || (prev.is_ascii_alphabetic() && cur.is_ascii_digit())
                || (prev.is_ascii_digit() && cur.is_ascii_alphabetic());
            if boundary {
                if i - seg_start >= 2 {
                    let seg: String = chars[seg_start..i]
                        .iter()
                        .map(|c| c.to_ascii_lowercase())
                        .collect();
                    out.push(seg);
                }
                seg_start = i;
            }
        }
        if seg_start > 0 && chars.len() - seg_start >= 2 {
            let seg: String = chars[seg_start..]
                .iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            out.push(seg);
        }
    }
}

const TOOL_XML_TAGS: &[(&str, &str)] = &[
    ("tools", "</tools>"),
    ("tool_definitions", "</tool_definitions>"),
    ("functions", "</functions>"),
    ("available_tools", "</available_tools>"),
    ("tool_declarations", "</tool_declarations>"),
];

/// Finds the earliest XML tool wrapper opening tag at or after `cursor`, supporting optional
/// attributes (e.g. `<tools format="json">`). Returns `(open_start, content_start, close_tag)`.
fn find_next_tool_xml_open(text: &str, cursor: usize) -> Option<(usize, usize, &'static str)> {
    let bytes = text.as_bytes();
    let mut best: Option<(usize, usize, &'static str)> = None;
    for &(tag, close_tag) in TOOL_XML_TAGS {
        let mut search_from = cursor;
        while let Some(rel) = text[search_from..].find('<') {
            let pos = search_from + rel;
            let after_lt = pos + 1;
            if text[after_lt..].starts_with(tag) {
                let after_tag = after_lt + tag.len();
                let next_b = bytes.get(after_tag).copied();
                if matches!(next_b, Some(b'>') | Some(b' ') | Some(b'\t') | Some(b'\n') | Some(b'\r'))
                    && let Some(gt_rel) = text[after_tag..].find('>')
                {
                    let content_start = after_tag + gt_rel + 1;
                    let cand = (pos, content_start, close_tag);
                    if best.is_none_or(|b| cand.0 < b.0) {
                        best = Some(cand);
                    }
                    break;
                }
            }
            search_from = pos + 1;
        }
    }
    best
}

/// Extracts balanced JSON objects representing tools from inside a tool wrapper slice,
/// unwrapping container objects such as `{"function_declarations": [...]}`, `{"tools": [...]}`,
/// or `{"functions": [...]}`.
fn extract_tools_from_slice(
    slice: &str,
    out: &mut Vec<ParsedToolSchema>,
    seen_names: &mut HashSet<String>,
) {
    let bytes = slice.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'{'
            && let Some(end) = find_balanced_json_object(bytes, i)
        {
            let raw = slice[i..=end].trim();
            if let Some(arr_slice) = extract_tool_container_array(raw) {
                extract_tools_from_slice(arr_slice, out, seen_names);
            } else if let Some(parsed) = parse_tool_json_object(raw)
                && seen_names.insert(parsed.name.clone())
            {
                out.push(parsed);
            }
            i = end + 1;
            continue;
        }
        i += 1;
    }
}

/// Extracts the inner array slice `[...]` from a tool wrapper object such as Gemini's
/// `{"function_declarations": [...]}` or `{"tools": [...]}` / `{"functions": [...]}`.
fn extract_tool_container_array(raw: &str) -> Option<&str> {
    let bytes = raw.as_bytes();
    for key in ["function_declarations", "tools", "functions"] {
        if let Some(val_start) = find_top_level_key_value_start(bytes, key)
            && bytes.get(val_start) == Some(&b'[')
            && let Some(val_end) = skip_json_value(bytes, val_start)
            && val_end > val_start + 1
        {
            return Some(&raw[val_start + 1..val_end - 1]);
        }
    }
    None
}

/// Scans prose outside `<tools>` blocks for standalone top-level JSON tool objects (or wrapper
/// containers like `{"function_declarations": [...]}`), stripping recognized tool schemas from
/// the returned prose while preserving ordinary prose/JSON intact.
fn extract_standalone_json_tools(
    text: &str,
    out: &mut Vec<ParsedToolSchema>,
    seen_names: &mut HashSet<String>,
) -> String {
    let bytes = text.as_bytes();
    let mut prose = String::with_capacity(text.len());
    let mut i = 0usize;
    let mut last_copied = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'{'
            && (i == 0 || matches!(bytes[i - 1], b'\n' | b'\r' | b' ' | b'\t' | b'[' | b','))
            && let Some(end) = find_balanced_json_object(bytes, i)
        {
            let raw = text[i..=end].trim();
            if let Some(arr_slice) = extract_tool_container_array(raw) {
                let mut temp = Vec::new();
                let mut temp_seen = seen_names.clone();
                extract_tools_from_slice(arr_slice, &mut temp, &mut temp_seen);
                let has_valid_tools = temp
                    .iter()
                    .any(|t| looks_like_tool_declaration(&t.raw_schema));
                if has_valid_tools {
                    prose.push_str(&text[last_copied..i]);
                    prose.push('\n');
                    for parsed in temp {
                        if seen_names.insert(parsed.name.clone()) {
                            out.push(parsed);
                        }
                    }
                    i = end + 1;
                    last_copied = i;
                    continue;
                }
            } else if looks_like_tool_declaration(raw)
                && let Some(parsed) = parse_tool_json_object(raw)
            {
                prose.push_str(&text[last_copied..i]);
                prose.push('\n');
                if seen_names.insert(parsed.name.clone()) {
                    out.push(parsed);
                }
                i = end + 1;
                last_copied = i;
                continue;
            }
            i = end + 1;
            continue;
        }
        i += 1;
    }
    if last_copied < text.len() {
        prose.push_str(&text[last_copied..]);
    }
    prose
}

/// Returns the inclusive byte index of the matching `}` for the `{` at `start`, respecting
/// JSON string literals and backslash escapes.
fn find_balanced_json_object(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start) != Some(&b'{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some(i);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// Conservative check preventing arbitrary JSON examples in prose from being misclassified as tools.
fn looks_like_tool_declaration(raw: &str) -> bool {
    let has_fn_wrapper = raw.contains("\"type\"") && raw.contains("\"function\"");
    let has_schema_key = raw.contains("\"parameters\"")
        || raw.contains("\"input_schema\"")
        || raw.contains("\"inputSchema\"")
        || raw.contains("\"parametersJsonSchema\"");
    raw.contains("\"name\"") && (has_fn_wrapper || has_schema_key)
}

/// Parses `name` and `description` from either OpenAI (`{"type":"function","function":{...}}`)
/// or flat/Anthropic (`{"name":"...","description":"...","input_schema":{...}}`) tool JSON.
pub(crate) fn parse_tool_json_object(raw: &str) -> Option<ParsedToolSchema> {
    // Prefer the inner `"function": { ... }` object when present (OpenAI Chat Completions format).
    let target = extract_named_json_object(raw, "function").unwrap_or(raw);
    let name = extract_top_level_json_string(target, "name")?;
    let name = name.trim().to_string();
    if name.is_empty() || name.len() > 128 {
        return None;
    }
    let description = extract_top_level_json_string(target, "description").unwrap_or_default();
    Some(ParsedToolSchema {
        name,
        description,
        raw_schema: raw.to_string(),
    })
}

/// Extracts the substring `{...}` bound to top-level key `wanted_key` inside a JSON object.
fn extract_named_json_object<'a>(json: &'a str, wanted_key: &str) -> Option<&'a str> {
    let bytes = json.as_bytes();
    let val_start = find_top_level_key_value_start(bytes, wanted_key)?;
    if bytes.get(val_start) != Some(&b'{') {
        return None;
    }
    let end = find_balanced_json_object(bytes, val_start)?;
    Some(&json[val_start..=end])
}

/// Extracts a decoded JSON string value bound to top-level key `wanted_key` inside a JSON object.
fn extract_top_level_json_string(json: &str, wanted_key: &str) -> Option<String> {
    let bytes = json.as_bytes();
    let val_start = find_top_level_key_value_start(bytes, wanted_key)?;
    if bytes.get(val_start) != Some(&b'"') {
        return None;
    }
    let (decoded, _) = decode_json_string(json, val_start)?;
    Some(decoded)
}

/// Finds the byte index of the first non-whitespace token of the value for top-level `wanted_key`.
fn find_top_level_key_value_start(bytes: &[u8], wanted_key: &str) -> Option<usize> {
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if bytes.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    let mut depth = 1usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || b == b',' {
            i += 1;
            continue;
        }
        if depth == 1 && b == b'"' {
            let (key, next_i) = decode_json_string_bytes(bytes, i)?;
            let mut j = next_i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if bytes.get(j) == Some(&b':') {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if key == wanted_key {
                    return Some(j);
                }
                i = skip_json_value(bytes, j)?;
                continue;
            }
            i = next_i;
            continue;
        }
        match b {
            b'"' => {
                let (_, next_i) = decode_json_string_bytes(bytes, i)?;
                i = next_i;
            }
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return None;
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

fn skip_json_value(bytes: &[u8], start: usize) -> Option<usize> {
    let b = *bytes.get(start)?;
    match b {
        b'"' => decode_json_string_bytes(bytes, start).map(|(_, next)| next),
        b'{' => find_balanced_json_object(bytes, start).map(|end| end + 1),
        b'[' => {
            let mut depth = 0usize;
            let mut in_str = false;
            let mut esc = false;
            let mut i = start;
            while i < bytes.len() {
                let c = bytes[i];
                if in_str {
                    if esc {
                        esc = false;
                    } else if c == b'\\' {
                        esc = true;
                    } else if c == b'"' {
                        in_str = false;
                    }
                } else if c == b'"' {
                    in_str = true;
                } else if c == b'[' {
                    depth += 1;
                } else if c == b']' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some(i + 1);
                    }
                }
                i += 1;
            }
            None
        }
        _ => {
            let mut i = start;
            while i < bytes.len() && !matches!(bytes[i], b',' | b'}' | b']' | b'\n' | b'\r') {
                i += 1;
            }
            Some(i)
        }
    }
}

fn decode_json_string(s: &str, quote_pos: usize) -> Option<(String, usize)> {
    decode_json_string_bytes(s.as_bytes(), quote_pos)
}

fn decode_json_string_bytes(bytes: &[u8], quote_pos: usize) -> Option<(String, usize)> {
    if bytes.get(quote_pos) != Some(&b'"') {
        return None;
    }
    let mut out = String::new();
    let mut i = quote_pos + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return Some((out, i + 1));
        }
        if b == b'\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0C'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' if i + 4 < bytes.len() => {
                    if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 5])
                        && let Ok(code) = u32::from_str_radix(hex, 16)
                    {
                        // Handle UTF-16 surrogate pairs (`\uD800..\uDBFF` + `\uDC00..\uDFFF`).
                        if (0xD800..=0xDBFF).contains(&code)
                            && i + 10 < bytes.len()
                            && bytes[i + 5] == b'\\'
                            && bytes[i + 6] == b'u'
                            && let Ok(lo_hex) = std::str::from_utf8(&bytes[i + 7..i + 11])
                            && let Ok(lo) = u32::from_str_radix(lo_hex, 16)
                            && (0xDC00..=0xDFFF).contains(&lo)
                        {
                            let cp = 0x10000 + ((code - 0xD800) << 10) + (lo - 0xDC00);
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                            i += 10;
                        } else if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                            i += 4;
                        } else {
                            i += 4;
                        }
                    } else {
                        i += 4;
                    }
                }
                other => out.push(other as char),
            }
            i += 1;
            continue;
        }
        // O(1) ASCII fast path; for multi-byte UTF-8 only validate the 1..=4 byte sequence.
        if b < 0x80 {
            out.push(b as char);
            i += 1;
            continue;
        }
        let width = match b {
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => return None,
        };
        if i + width > bytes.len() {
            return None;
        }
        let ch = std::str::from_utf8(&bytes[i..i + width])
            .ok()?
            .chars()
            .next()?;
        out.push(ch);
        i += width;
    }
    None
}

fn concise_first_sentence(desc: &str, max_chars: usize) -> String {
    let collapsed = desc.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return String::new();
    }
    let first = collapsed
        .split_once(". ")
        .map(|(a, _)| a)
        .unwrap_or(&collapsed);
    let total_chars = first.chars().count();
    if total_chars <= max_chars {
        return first.trim_end_matches('.').trim().to_string();
    }
    let keep = max_chars.saturating_sub(3);
    let prefix: String = first.chars().take(keep).collect();
    let trimmed = prefix.trim_end_matches([' ', '.']);
    if trimmed.is_empty() {
        return String::new();
    }
    format!("{trimmed}...")
}

/// Splits non-tool system instructions on markdown headings (`# `, `## `, `### `) and paragraph
/// boundaries, carrying the active heading breadcrumb onto continuation chunks while ignoring
/// `#` comments inside fenced code blocks.
fn split_system_sections(text: &str, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut active_heading = String::new();
    let mut cur = String::new();
    let mut in_code_fence = false;

    let flush = |cur: &mut String, out: &mut Vec<String>| {
        let trimmed = cur.trim();
        if trimmed.len() >= 12 {
            out.push(trimmed.to_string());
        }
        cur.clear();
    };

    for raw_line in text.lines() {
        let line = raw_line.trim_end();
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_code_fence = !in_code_fence;
        }
        let is_heading = !in_code_fence
            && (trimmed.starts_with("# ")
                || trimmed.starts_with("## ")
                || trimmed.starts_with("### "));

        if is_heading {
            flush(&mut cur, &mut out);
            active_heading = trimmed.to_string();
            cur.push_str(trimmed);
            continue;
        }

        if trimmed.is_empty() {
            if cur.len() >= (max_chars * 2) / 3 {
                flush(&mut cur, &mut out);
            } else if !cur.is_empty() && !cur.ends_with("\n\n") {
                cur.push('\n');
            }
            continue;
        }

        let needed = line.len() + usize::from(!cur.is_empty());
        if !cur.is_empty() && cur.len() + needed > max_chars {
            flush(&mut cur, &mut out);
            if !active_heading.is_empty() && active_heading.len() + line.len() + 2 <= max_chars {
                cur.push_str(&active_heading);
                cur.push('\n');
            }
        }
        if !cur.is_empty() && !cur.ends_with('\n') {
            cur.push('\n');
        }
        cur.push_str(line);
    }
    flush(&mut cur, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qwen_tools_block_jsonl_and_system_sections() {
        let prompt = r#"# Environment
Autarch is an Ubuntu headless machine on LAN 192.168.1.6.
Never emit localhost links.

<tools>
{"type":"function","function":{"name":"bash","description":"Execute a shell command in the workspace.","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}
{"type":"function","function":{"name":"comfyui_generate","description":"Generate an image using local ComfyUI workflows.","parameters":{"type":"object","properties":{"prompt":{"type":"string"},"seed":{"type":"integer"}},"required":["prompt"]}}}
</tools>

# Guidelines
Always run tests before declaring a task complete.
"#;
        let split = parse_system_overflow(prompt, 1200);
        assert_eq!(split.tool_schemas.len(), 2);
        assert_eq!(split.tool_schemas[0].name, "bash");
        assert_eq!(split.tool_schemas[1].name, "comfyui_generate");
        assert!(split.tool_schemas[1].raw_schema.contains("\"seed\""));
        assert!(split.system_sections.len() >= 2);
        assert!(split.system_sections.iter().any(|s| s.contains("192.168.1.6")));
        assert!(split.system_sections.iter().any(|s| s.contains("Always run tests")));

        let dir = format_tool_directory(&split.tool_schemas, 512);
        assert!(dir.contains("- bash:"));
        assert!(dir.contains("- comfyui_generate:"));
    }

    #[test]
    fn parses_json_array_and_anthropic_input_schema_tools() {
        let prompt = r#"<tools>
[
  {"name": "readFile", "description": "Read a file from disk.", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},
  {"name": "git_diff_stat", "description": "Show git diff summary.", "parameters": {"type": "object"}}
]
</tools>"#;
        let split = parse_system_overflow(prompt, 1200);
        assert_eq!(split.tool_schemas.len(), 2);
        assert_eq!(split.tool_schemas[0].name, "readFile");
        assert_eq!(split.tool_schemas[1].name, "git_diff_stat");

        let toks = extract_tool_content_words("readFile", &split.tool_schemas[0].raw_schema);
        assert!(toks.contains(&"readfile".to_string()));
        assert!(toks.contains(&"read".to_string()));
        assert!(toks.contains(&"file".to_string()));

        let toks2 = extract_tool_content_words("comfyui_generate", "{}");
        assert!(toks2.contains(&"comfyui_generate".to_string()));
        assert!(toks2.contains(&"comfyui".to_string()));
        assert!(toks2.contains(&"generate".to_string()));
    }

    #[test]
    fn parses_standalone_json_tool_outside_tags() {
        let prompt = "Developer rules here.\n\n{\"type\":\"function\",\"function\":{\"name\":\"search_docs\",\"description\":\"Search internal docs\",\"parameters\":{\"type\":\"object\"}}}\n\nMore instructions for the coding agent.";
        let split = parse_system_overflow(prompt, 1200);
        assert_eq!(split.tool_schemas.len(), 1);
        assert_eq!(split.tool_schemas[0].name, "search_docs");
        assert!(!split.system_sections.iter().any(|s| s.contains("search_docs")));
    }

    #[test]
    fn parses_gemini_mcp_xml_variants_surrogates_camelcase_and_code_fences() {
        let prompt = r#"# Setup
Run checks carefully:
```bash
# not a heading inside code fence
echo ok
```

<tool_definitions format="json">
{"function_declarations": [
  {"name": "fetchOrderStatus", "description": "Inspect order status \uD83D\uDE80 with an intentionally very long description that should end with a clean ellipsis when truncated to budget", "parametersJsonSchema": {"type": "object", "properties": {"maxOutputTokens": {"type": "integer"}}}},
  {"name": "mcp_query_db", "description": "Query database via MCP.", "inputSchema": {"type": "object", "properties": {"tableName": {"type": "string"}}}}
]}
</tool_definitions>
"#;
        let split = parse_system_overflow(prompt, 1200);
        assert_eq!(split.tool_schemas.len(), 2);
        assert_eq!(split.tool_schemas[0].name, "fetchOrderStatus");
        assert!(split.tool_schemas[0].description.contains('🚀'));
        assert_eq!(split.tool_schemas[1].name, "mcp_query_db");
        assert!(
            !split.system_sections.iter().any(|s| s.starts_with("# not a heading")),
            "fenced comment split into section: {:?}",
            split.system_sections
        );

        let dir = format_tool_directory(&split.tool_schemas, 512);
        assert!(dir.contains("..."), "expected ellipsis in truncated dir: {dir}");

        let toks = extract_tool_content_words(
            &split.tool_schemas[0].name,
            &split.tool_schemas[0].raw_schema,
        );
        assert!(toks.contains(&"output".to_string()), "missing camelCase param subtoken: {toks:?}");
        assert!(toks.contains(&"tokens".to_string()), "missing camelCase param subtoken: {toks:?}");
    }
}
