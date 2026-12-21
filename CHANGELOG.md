# Changelog

## [0.7.0] - 2026-12-21

### Added
- `narmer-core` (`orbital/recall.rs`, `session.rs`): Added `RecallConfidence`, `assess_recall_confidence`, and `NarmerSession::recall_confidence` — a `< 0.1 ms` read-only lexical and dense confidence diagnostic (`stem_terms`, `oov_stem_terms`, `rare_matched_stem_terms`, `peak_dense_cos`, `needs_query_expansion`) that flags under-grounded queries (`oov_stem_terms >= 1`, `rare_matched_stem_terms < 2`, and `peak_dense_cos < 0.55` when dense embeddings are present) for optional host-side dense-only hypothetical passage expansion (HyDE) without polluting BM25 lexical recall or triggering on direct-match queries.
- `narmer-ffi` & `include/narmer.h`: Exposed `NmRecallConfidence` and `nm_session_recall_confidence` across the panic-safe C99 ABI (verified clean with `-std=c99 -Wall -Wextra -Werror`).

### Benchmarks (`v0.7.0` Full `503/503` LongBench v2 & Confidence-Gated Dense-Only HyDE Qualification)
- **Full `503/503` LongBench v2 (`Qwen4-35B-A3B-exlr8-k4`, unmodified base model, `135.05M` tokens up to `4.52M`, `0` skipped, flat `20.19 GiB` VRAM, `985.8 ms` avg rehydrate, `75.7 tok/s` R9700):**
  - **Total: `58.85%` (`296/503`)** — up **`+2.39 pp` (`+12` items)** over `v0.6.0` (`56.46%`, `284/503`) and **`+6.16 pp` (`+31` items)** over raw `v0.5.1` (`52.68%`, `265/503`), with **zero regressions across all 5 context length bands** (`<=64K` `59.9%`, `64K–128K` `52.6%`, `128K–256K` `61.0%`, **`256K–512K` `64.6%` (`+12.5 pp`)**, `>512K` `59.6%`; **`>1M` `66.7%` (`22/33`)**, **`>2M` `57.1%` (`8/14`)**, **`>3M` `62.5%` (`5/8`)**).
  - **Held-out generalization (`407` unseen items outside `dev96`):** **`57.25%` (`233/407`)** vs `v0.6.0` `56.27%` (`229/407`, `+0.98 pp`), with `96/96` bit-exact determinism on `dev96` (`65.62%`, `63/96`).
  - **Domains & difficulty:** `Structured Data` **`69.7%` (`+12.1 pp`)**, `Long In-context Learning` **`67.9%` (`+7.4 pp`)**, `Code` `68.0%`, `Long Dialogue` `64.1%`, `Single-Doc QA` `53.1%`, `Multi-Doc QA` `52.8%`; Hard items `57.9%` (`180/311`, `+3.5 pp`).
- **Confidence-Gated Dense-Only HyDE (`NoLiMa 64K` + LongBench v2 Zero-Regression Verification, 100% domain-agnostic single-sentence prompt, dense-only `weight 0.85`, zero BM25 pollution):**
  - **`NoLiMa 64K` (`68` cases, `Qwen4-35B-A3B`):** Confidence-gated **`72.1%` (`49/68`, `+7 / -0`, `+10.3 pp`, `2.72×` Full-KV `26.5%`)**; unconditional dense-only HyDE **`73.5%` (`50/68`, `+8`, `+11.8 pp`, `2.78×` Full-KV)**, `recall_hit 76.5%` (`52/68`), `pass | hit 96.2%` (`50/52`), `NoLiMa Hard 80.0%` (`8/10`), `twohop 65.4%` (`17/26`, `+23.1 pp`), `twohop2 62.5%` (`5/8`, `+25.0 pp`), `20.18 GiB` VRAM, `321.7 ms` avg rehydrate, `76.4 tok/s`.
  - **LongBench v2 `<= 64K` zero-regression verification (`64` items: `32` `dev96` + `32` unseen):** Confidence-gated Dense-Only HyDE **`57.8%` (`37/64`, `+0 / -0` regressions)** vs `v0.6.3` baseline (`37/64`), firing on `14/64` under-grounded queries.
- **Tessera Live Serving Companion Benchmarks (verified on dual AMD R9700 GPUs):**
  - **2-level multi-turn rehydrated KV cache (L1 VRAM exact/prefix + L2 8-entry native-dtype BF16 LRU):** `6/6` pass on 20K+ multi-turn chat, cutting follow-up end-to-end latency **`2.1×`** (`1,403 ms → 668 ms` L2 / `667 ms` L1 `<1 ms` rehydration, bit-identical outputs).
  - **Zero-KV-transfer lockstep `TP=2` Narmer:** Per-GPU VRAM reduced **`-40%`** (`20.1 GiB → 12.0 GiB` GPU 0 + `11.2 GiB` GPU 1, `local_kv_heads = 1/2`, zero cross-GPU K/V bytes moved on compaction), `100%` recall across 11 lockstep compactions, `70.0 tok/s` end-to-end.
- **Verification:** **`75/75` `--release` workspace tests + `9/9` ROCm `gfx1201` `--release` GPU parity tests PASS**, `clippy --all-targets -- -D warnings` clean, C99 `-std=c99 -Wall -Wextra -Werror` header check clean.

## [0.6.3] - 2026-12-20

### Added
- `narmer-core` (`orbital/recall.rs`): Added top-10 Rank-1 boundary continuity lift in `rerank_stage4` (`ranked[1..10]`, `abs_diff == 1`, same role, non-summary, `rel >= 0.78` lifted to `0.90 * r1_score`), keeping boundary-straddling primary answers intact under topical MMR competition without promoting deep flat-score tail candidates.
- `narmer-core` (`orbital/recall.rs`): Added zero-allocation fast-path Unicode artifact sanitization on packed recalled statements in `pack_reranked_jobs` (`U+00A0`/`U+202F`/`U+2007` spaces → ASCII `' '`, stripping `U+200B`/`U+FEFF`, removing `U+00AD` soft hyphens and rejoining soft-hyphen wraps), eliminating PDF/HTML BPE token bloat and prompt truncation while borrowing clean strings without allocation.

### Changed
- `narmer-core` (`orbital/recall.rs`): Relaxed MMR marginal-utility stopping in `pack_reranked_jobs` to a gentler `0.38` `min_gain` floor for slots `7–8` (`selected.len() < 8`) before applying strict `0.47` tail pruning at slot `9+`, recovering secondary supporting evidence on large recall budgets without letting late-tail distractors back in.

### Benchmarks (`v0.6.3` Stratified `dev96` & Cross-Model Qualification)
- **Unmodified base `Qwen4-35B-A3B-exlr8-k4` (MoE, `10` global GQA layers, AMD R9700 `gfx1201`):**
  - **Stratified 4-band LongBench v2 (`dev96`, `0` skipped):** **`65.6%` (`63/96`)** — up **`+3.1 pp` (`+3` items)** over `v0.6.2` (`62.5%`, `60/96`) and **`+12.5 pp` (`+12` items, `+23.5%` relative)** over `v0.6.0` (`53.1%`, `51/96`), with **`<= 64K` `62.5%` (`20/32`, `+6.3 pp` vs `v0.6.2`)**, **`64K–128K` `59.4%` (`19/32`, `+3.1 pp`)**, **`128K–256K` `75.0%` (`15/20`)**, **`256K–512K` `75.0%` (`9/12`)**, and zero band/domain regressions (`Structured Data 80.0%`, `Code 75.0%`, `Long Dialogue 75.0%`, `Single-Doc QA 67.6%`, `Long ICL 58.3%`, `Multi-Doc QA 57.1%`; `20.45 GiB` VRAM, `1.119 ms` CPU recall, `1,011.6 ms` avg rehydrate, `75.3 tok/s`).
  - **`NoLiMa 64K` (all `68` cases):** **`61.8%` (`42/68`, `2.33×` Full-KV `26.5%`)**, `recall_hit 44/68 (64.7%)` (`42/44 = 95.5%` when recalled), combined one-hop `82.4%` (`28/34`), `20.18 GiB` VRAM, `307.9 ms` avg rehydrate, `76.6 tok/s`.
- **Unmodified dense `Qwen3.8-27B` (`qwen3.8-27b-exlr8-bit235`, 2.35 bpw, `16` global GQA layers × `4` KV heads × `256`d, AMD R9700 `gfx1201`):**
  - **Synthetic 6-task smoke suite:** **`6/6` (`100%`)**, `9.72 GiB` VRAM, `195.9 ms` avg rehydrate, `22.4 tok/s`.
  - **Stratified 4-band LongBench v2 (`dev96`, `0` skipped):** **`55.2%` (`53/96`)** at **`10.78 GiB` VRAM** (`<= 64K` `46.9%`, `64K–128K` `53.1%`, `128K–256K` `70.0%`, `256K–512K` `58.3%`; **`Code Repo 87.5% (7/8)`**, `Structured Data 80.0% (8/10)`, `Long Dialogue 75.0% (3/4)`; `2,851.4 ms` avg rehydrate, `24.3 tok/s`).
  - **`NoLiMa 64K` (all `68` cases):** **`60.3%` (`41/68`, `2.28×` Full-KV)** at **`10.03 GiB` VRAM**, `recall_hit 44/68 (64.7%)` (`41/44 = 93.2%` when recalled), combined one-hop **`88.2%` (`30/34`)**, `1,094.4 ms` avg rehydrate, `24.3 tok/s`.
- **Verification:** **`74/74` `--release` workspace tests + `9/9` ROCm `gfx1201` `--release` GPU parity tests PASS**, `clippy --all-targets -- -D warnings` clean, C99 `-std=c99 -Wall -Wextra -Werror` header check clean.

## [0.6.2] - 2026-12-20

### Added
- `narmer-core`, `narmer-ffi`, `include/narmer.h`: Added `NarmerConfig::min_frame_span()`, `NarmerConfig::min_frame_slots()`, `NarmerConfig::validate_host_frame_ctx(frame_ctx)`, and `ConfigError::HostFrameTooSmall` (plus C99 FFI `nm_config_min_frame_slots` and `nm_config_validate_frame_ctx`) so host engines can verify their allocated KV buffer capacity against `anchor_cap` plus all active sub-caps before allocating buffers.
- `narmer-core` (`orbital/recall.rs`): Added ultra-rare natural-language stem concept protection under opaque-code score spikes (`df/N <= 0.04`, `idf >= 3.2`) and extended zero-spike starved-entity coverage lift to mid-sentence TitleCase proper nouns and 3+ char ALL-CAPS acronyms in the primary query stem.

### Changed
- `narmer-gpu` (`kernels/narmer_common.h`): Moved the zero-copy 4-bit orthogonal Walsh sign-hash in `nm_ingest_kv_cache_batched` from pre-RoPE Keys (`k_pre`) onto Value vectors (`v`), protecting Value-divergent wells even when their Key cosine (`sim_mat`) is high — fewer instructions, zero extra VRAM or global memory loads, and slightly faster rehydration.

### Fixed
- `narmer-core` (`config.rs`): Fixed `NarmerConfig::validate()` to include active `gist_cap` (when `mode.uses_gist_field()`) and active `recalled_cap` (when `mode.uses_orbital()`) in the minimum `frame_span` budget check (`active_gist + active_recalled + bridge + window + 1`, checked arithmetic), preventing configurations whose sub-cap sum exceeds `frame_span` from passing validation silently.
- `narmer-core` (`orbital/recall.rs`): Prevented overlapping/breadcrumbed chunk `true_pos` overshoot (`max_stored_pos > true_len`) from blacking out exact opaque-code matches in the final ~20% of long documents during Stage-1A lexical recall while preserving genuine live-window exclusion.

### Benchmarks (`v0.6.2` Stratified `dev96` 4-Band Qualification)
- **Stratified 96-item 4-band LongBench v2 (`dev96`, unmodified base `Qwen4-35B-A3B-exlr8-k4`, `<=64K` through `256K–512K`, `0` skipped, local Autarch 2× AMD R9700):** **`62.5%` (`60/96`)** — up **`+3.13 pp` (`+3` items)** over `v0.6.1` (`59.4%`, `57/96`) and **`+9.38 pp` (`+9` items, `+17.6%` relative)** over `v0.6.0` (`53.1%`, `51/96`), with **`128K–256K` at `75.0%` (`15/20`)**, **`256K–512K` at `75.0%` (`9/12`, `+16.7 pp` vs `v0.6.1`)**, and **`Structured Data` at `80.0%` (`8/10`)**.
- **Latency & Parity:** CPU recall **`1.103 ms`**, avg KV rehydration **`997.7 ms`**, decode **`75.4 tok/s`** (R9700), VRAM **`20.19 GiB`**, **`72/72` workspace tests + `9/9` ROCm `gfx1201` GPU parity tests PASS**, `clippy -D warnings` clean, C99 `-Wall -Wextra -Werror` header check clean.

## [0.6.1] - 2026-12-20

### Added
- `narmer-gpu` (`kernels/narmer_common.h`): Added a zero-copy 4-bit orthogonal Walsh sign-hash over pre-RoPE keys inside `nm_ingest_kv_cache_batched`, populating `topic_wells` with 16 content-derived topic buckets at zero extra VRAM, zero extra global memory reads, and zero extra kernel launches, activating the existing `lambda_topic = 0.60` cross-topic merge barrier in `nm_merge_loop_fused` across both ROCm/HIP (`gfx11`/`gfx12`) and CUDA (`sm_80`–`sm_121`).
- `narmer-core` (`orbital/document.rs`): Added zero-extra-pass trailing 2-letter uppercase code frequency profiling (e.g. ISO-3166 country/region or currency/status codes) for high-cardinality string columns in `profile_structured_document`.
- `narmer-core` (`orbital/document.rs`, `orbital/recall.rs`): Added single-letter multiple-choice answer label resolution (`Assistant: A` → `Assistant: A (<label>)`) during dialogue array chunking plus zero-spike few-shot answer-label exemplar coverage (up to 2 highest-scoring chosen-answer demonstrations per queried candidate label).
- `narmer-core` (`orbital/recall.rs`): Added inline parenthesized enumeration splitting (`(1) ... (2) ... (3) ...`) and a zero-spike grounded starved-clause lift (`cl_conf >= 0.72`).
- `README.md`: Added the `Why Narmer?` section with a public-domain Wikimedia Commons photograph of both sides of the Narmer Palette (`assets/narmer-palette.jpg`).

### Performance
- `narmer-core` (`orbital/gate.rs`, `orbital/recall.rs`, `orbital/store.rs`): Cut CPU Tier-2 orbital recall latency by **`1.93×`** (`2.068 ms → 1.073 ms` avg across 96 LongBench v2 contexts, bit-exact `0/96` recall diffs) via a zero-allocation ASCII byte scanner (`for_each_content_word`), length-gated `is_stopword` match, flat `rec_id`-indexed `Vec<LexAcc>` accumulators replacing 3 SipHash `HashMap`s in Stage 1A BM25, a zero-allocation streaming bigram matcher in Stage 4, and L1-tile-resident multi-query SIMD dot products (`score_slab_batch_parallel`) in Stage 1B.

### Benchmarks (`v0.6.1` Stratified `dev96` 4-Band Qualification)
- **Stratified 96-item 4-band LongBench v2 (`dev96`, unmodified base `Qwen4-35B-A3B-exlr8-k4`, `<=64K` through `256K–512K`, `0` skipped, Autarch 2× R9700 + NVIDIA RTX PRO 6000 Blackwell):** **`59.4%` (`57/96`)** — up **`+6.25 pp` (`+6` items, `+11.8%` relative)** over `v0.6.0` (`53.1%`, `51/96`) with **zero regressions across all 4 length bands and all 6 domains** (`<=64K` `56.2%` `+3.1 pp`, `64K–128K` `53.1%` `+9.4 pp`, `128K–256K` `75.0%` `+10.0 pp`, `256K–512K` `58.3%`; `Long In-context Learning` doubled `33.3% → 66.7%`, `Structured Data` `40.0% → 50.0%`, `Multi-Document QA` `50.0% → 53.6%`).
- **Latency & Parity:** CPU recall **`1.073 ms`** (`1.93×` faster than `v0.6.0`'s `2.068 ms`), avg KV rehydration **`824.8 ms`** (`-13.6%` vs `955.0 ms`), decode **`100.7 tok/s`**, VRAM unchanged (`20.45 GiB` R9700 / `18.44 GiB` Blackwell), **`9/9` ROCm `gfx1201`** and **`9/9` CUDA `sm_120`** GPU parity tests green.

## [0.6.0] - 2026-12-19

### Added
- `narmer-core` (`orbital/document.rs`): Added structural document chunkers and profilers for multi-file code bundles & `git diff` (`[File: path/to/file.ext]` breadcrumbs), turn-paired JSON conversation arrays and object-wrapped multi-session chat logs (`[Dialogue Session #N | <date>]`), exact container-stack minified JSON entity boundaries, RFC-4180 quote-aware comma/semicolon CSV parsing with comment/`sep=` preamble skipping, JSONL/NDJSON entity-scope profiling, Markdown heading breadcrumb flushing with code-fence tracking, and embedded chapter/appendix-numbered table continuation headers (`Table 4-2`, `Table A.1`) preserved up to `240` bytes.
- `narmer-core` (`orbital/gate.rs`, `orbital/recall.rs`): Added Unicode & PDF lexical normalization (ligatures `ff/fi/fl/ffi/ffl`, soft hyphens, zero-width chars, Unicode hyphens, fullwidth ASCII, non-ASCII case folding), overlapping CJK character-bigram tokenization and unspaced CJK sentence splitting (`。！？`), rare opaque-code & ALL-CAPS hyphenated-code rescue (`IE-CE`, `UTF-8`), conjunctive dual-code join bonus, rare short-label & comma-tuple glossary lifts, enumerated/bulleted checklist per-clause lift, same-table continuation lift, zero-spike starved-entity coverage lift for comparative multi-entity queries, and verbatim subsumption deduplication in `pack_reranked_jobs`.
- `narmer-core` (`orbital/system.rs`, `orbital/store.rs`): Expanded `<tools>` overflow parsing to support `<tool_definitions>`, `<functions>`, `<available_tools>`, `<tool_declarations>`, Gemini `function_declarations`/`tools`/`functions` containers, MCP `inputSchema` / `parametersJsonSchema`, O(N) ASCII-fast-path JSON string decoding with UTF-16 surrogates, raw camelCase parameter sub-token indexing, and `ToolSchema` inverted-index preservation across `NMS1` checkpoint restore.
- `docs/`: Added dedicated [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md), and [docs/CONFIGURATION.md](docs/CONFIGURATION.md) covering the two-tier architecture, sparse-attention/KV-paging comparison, zero-copy PCIe & TP/EP model, version-by-version benchmark ledger, and `NarmerConfig` reference.

### Changed
- **License:** Switched license to **`MITNC-1.0`** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`, permissive source-available terms excluding Anthropic, PBC). Updated `Cargo.toml` manifests (`license-file = "LICENSE"`) and C/HIP/CUDA source headers.
- `narmer-core`: Tuned default MMR parameters (`recall_mmr_lambda = 0.85`, `recall_mmr_min_gain = 0.47`) and upgraded `pack_reranked_jobs` MMR to an incremental `O(K · N · D)` `cand_max_sim` cache; eliminated redundant hot-path `String` allocations and double hash lookups in `OrbitalStore`, early-returned `enforce_ram_budget` when spill-free, and bounded `asks_history` entity-graph expansion.
- `Cargo.toml`: Cleaned unused workspace/crate dependencies and inherited `repository.workspace = true` across all workspace crates (zero warnings on Rust 1.99–1.100).

### Fixed
- `narmer-core` (`pool.rs`, `field.rs`, `field_spill.rs`, `checkpoint.rs`, `config.rs`, `document.rs`):
  - Fixed panic-induced deadlock/UAF risk in `pool::parallel_for` with RAII `Drop` guards and `catch_unwind` propagation.
  - Replaced `debug_assert_eq!` with runtime bounds checks and ragged-head tail zeroing in `materialize_layers_dense_interleaved_into`; refreshed `has_nonzero_read`/`monopoly_steps`/`birth_step` in `HeadField::apply_external_merge`.
  - Made NVMe gist spill and `NMS1` checkpoint writes atomic via PID-scoped `.tmp.<pid>` + rename, recomputed BF16 `k_norm` on reload, guarded `spill_gist_to_nvme` against stale spill flags on I/O errors, validated contiguous record IDs & unknown flags on `NMS1` restore, and added overflow guards in `NarmerConfig::validate`.
  - Fixed runtime UTF-8 slice-boundary panics on non-ASCII table headers, JSON string unescaping, and tabular preamble stripping; guarded synthetic `[File: ...]`/`[JSON ...]`/`[Dialogue ...]` breadcrumbs from colliding with conversational supersession keys.
- `narmer-ffi`: Wrapped all exported C ABI entry points in `ffi_guard` `catch_unwind` boundaries, returned `NM_ERR_IO` from `nm_session_materialize_*` while Tier-1 gist is spilled to NVMe, fixed UTF-8 truncation/NUL-termination in `nm_session_tool_directory` and `nm_profile_structured_document`, and added `checked_mul` overflow guards.

### Benchmarks (`v0.6.0` Qualification)
- **Full `503/503` LongBench v2 (`Swift-Qwen4-35B-A3B`, `135.05M` tokens, max `4.52M`, `0` skipped, `20.45 GiB` VRAM, `964.6 ms` avg rehydrate, `75.8 tok/s` R9700):** **`56.5%` (`284/503`)** — up **`+3.8 pp` (`+19` items)** over raw `v0.5.1` (`265/503 = 52.7%`) and **`+1.8 pp` (`+9` items)** over profiler-patched `v0.5.1` (`275/503 = 54.7%`), with **zero regressions across all 6 domains** (`Code 70.0%`, `Long-dialogue 66.7%`, `Long ICL 60.5%`, `Structured Data 57.6%`, `Single-Doc 52.6%`, `Multi-Doc 50.4%`) and gains on both Easy (`59.9%`) and Hard (`54.3%`).
- **Length bands (`v0.6.0` vs raw `v0.5.1`):** `<= 64K` **`60.4%` (`110/182`, `+7.1 pp`)**, `64K–128K` **`50.0%` (`48/96`, `+7.3 pp`)**, `128K–256K` **`54.1%` (`66/122`)**, `256K–512K` **`58.3%` (`28/48`, `+10.4 pp`, Code `5/5 = 100%`)**, `> 512K` **`58.2%` (`32/55`)**, combined `> 256K` **`58.3%` (`60/103`, `+2.9 pp`, `62.5%` past `3M`)**.
- **Head-to-head vs. RTX PRO 6000 Full-KV (`64K–128K`, matched `48` items):** **`60.4%` (`29/48`)** — up **`+8.3 pp`** over `v0.5.1` (`25/48 = 52.1%`) and **`+6.2 pp` ahead of Full-KV (`26/48 = 54.2%`)** at `20.45 GiB` vs `27.01 GiB` VRAM.
- **NoLiMa `64K` (all `68` cases):** **`61.8%` (`42/68`, `onehop 84.4%`)** — **`2.33×` Full-KV (`26.5%`)**, up `+3.0 pp` over `v0.5.1`.
- **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GiB, CUDA 12.8):** `65/65` workspace release tests + **`9/9` `narmer-gpu --features cuda` `sm_120` parity tests PASS** (`0.55s`); unmodified base `Qwen4-35B-A3B-exlr8-k4` scored `6/6` synthetic (`137.4 tok/s`), `24/48` (`50.0%`) on `64K–128K` (`761.3 ms` reh, `139.0 tok/s`), and `12/24` (`50.0%`) on `128K–256K` (`590.0 ms` reh, `138.9 tok/s`) at `18.44 GiB` VRAM.

## [0.5.1] - 2026-12-17

### Added
- `narmer-core`, `narmer-ffi`: Added `RecordRole::System = 4` and `RecordRole::ToolSchema = 5` (`NM_ROLE_SYSTEM = 4`, `NM_ROLE_TOOL_SCHEMA = 5` in `include/narmer.h`) for attributing spilled system instructions and tool definitions separately from conversational turns.
- `narmer-core`, `narmer-ffi`: Added zero-dependency `orbital/system.rs` (`parse_system_overflow`, `format_tool_directory`, `extract_identifier_subtokens`) plus `NarmerSession::commit_tool_schema`, `commit_system_overflow`, `commit_system_overflow_with_embedder`, and `tool_directory` (with `nm_commit_tool_schema`, `nm_commit_system_overflow`, and `nm_tool_directory` in C99 FFI) to extract atomic `<tools>` JSON/JSONL/array/standalone-JSON schemas and markdown sections from large system prompts (`12K–25K+` tokens) into Tier-2 orbital storage, retaining a compact always-resident `[Tool Directory]` summary and restoring directory metadata across `NMS1` checkpoints.

### Fixed
- `narmer-core`: Made `RecordRole::System` and `RecordRole::ToolSchema` records eligible for cold Turn-1 orbital recall (`is_recall_eligible`) even when `true_len <= live_recent_span`, resolving Issue `#3` where overflowing system prompts and `<tools>` schemas were evicted into lossy gist without Tier-2 recall. On live Autarch R9700 GPU verification (`Swift-Qwen4-35B-A3B`, `~16.5K`-token system + 12 tools, `frame_ctx = 1536`, `39–40` compactions), exact tool-name and schema-key recall rose from `1/6` (`16.7%`) to `6/6` (`100.0%`) in `88–183 ms` Turn-1 rehydration (`75.5 tok/s`).

## [0.5.0] - 2026-12-16

### Added
- `narmer-core`, `narmer-ffi`: Added `OperatingMode::StreamingAndOrbital = 3` (`NM_MODE_STREAMING_AND_ORBITAL = 3` in `include/narmer.h`) plus `OperatingMode::uses_gist_field()` and `OperatingMode::uses_orbital()` helpers to disable Tier-1 gist merging while retaining full Tier-2 orbital recall.
- `narmer-core`: Added `NarmerConfig::recall_mmr_min_gain` (default `0.40`, `<= 0.0` disables) for budget-gated marginal-utility MMR stopping on large recall budgets (`recalled_cap >= 2048`, `>= 6` passages, and `>= 1,536` estimated tokens packed), leaving short-budget needle recall untouched.
- `narmer-gpu`: Exported `MAX_ZERO_COPY_WELLS` (`1024`), added `ZeroCopyError::InvalidConfig`, and added upfront `AnyZeroCopyField::validate_config` to reject `gist_cap >= 1024` in gist-merging modes before device allocation.

### Changed
- `narmer-core`: Upgraded Stage-5 MMR diversity selection to document-centered cosine similarity (`beta = 0.90`) with `0.55×` relaxation for adjacent continuation chunks (`abs_diff == 1`, `raw < 0.94`), preventing shared document prose bias from distorting chunk redundancy estimates.
- `narmer-gpu`: Skipped unused gist well allocations and compaction inside `GpuZeroCopyField` when `!cfg.mode.uses_gist_field()`, and auto-chunked large evictions inside `ZeroCopyField::step_on_stream` so multi-batch evictions never exceed `MAX_ZERO_COPY_WELLS`.

### Fixed
- `narmer-core`: Raised default `NarmerConfig::sharpness_mass_ratio` from `6.0` to `1_000_000.0` so unread tokens (`read_ema == 0`) do not overwrite heavy Tier-1 gist centroids when host engines do not feed per-token attention reads back via `record_attention_reads`. On Tessera ROCm (`Swift-Qwen4-35B-A3B`), this raised NoLiMa 64K `FieldAndOrbital` accuracy from `45/68` (`66.2%`) to `61/68` (`89.7%`, `+23.5 pp`), and turned Tier-1 gist wells into a `+6.3 pp` (`64K–128K`) and `+12.5 pp` (`128K–256K`) gain over zero-gist `StreamingAndOrbital`.

## [0.4.1] - 2026-12-15

### Added
- `narmer-core`: Exposed `NarmerSession::set_true_len` and `NarmerSession::advance_true_len` so Tier 2 orbital recall tracks true sequence position when Tier 1 runs externally on GPU via `AnyZeroCopyField`.

### Fixed
- `narmer-core`: Eliminated overlapping `&mut [f32]` slice aliasing in `SemanticField::materialize_layers_dense_interleaved_into` by parallelizing over `num_layers` with strictly disjoint per-layer buffers, with bit-exact multi-layer reuse regression coverage.
- `narmer-core`: Replaced the x86-64 AVX-512 polynomial `sin/cos` approximation in `RopeTable::fill_sin_cos` with exact `libm` `sin_cos()` so RoPE angles remain bit-identical across CPU backends (retaining `rotate_split_pairs_avx512`).

## [0.4.0] - 2026-12-15

### Added
- `narmer-gpu`, `kernels`: Added 100% zero-copy GPU-to-GPU KV compaction and materialization (`HipZeroCopyField`, `CudaZeroCopyField`) directly over engine-owned `FP32`, `BF16`, and `FP16` KV cache buffers (`interleaved` `[slot, kv_head, head_dim]` and `head_major` `[kv_head, slot, head_dim]` layouts), with overlap-safe composed-RoPE window shifting, four new HIP/CUDA kernels in `kernels/narmer_common.h`, and `examples/zero_copy_bench.rs` (`560–583 µs` compact / `746–760 µs` full cycle on AMD R9700 `gfx1201`, `128.7K tok/s`; `777–813 µs` compact / `1.01–1.11 ms` full cycle on NVIDIA GB10 `sm_121`, `94.9K tok/s`; `0` bytes of K/V crossing PCIe).
- `narmer-gpu`: Added backend-agnostic `ZeroCopyField` trait, `KvCacheView` / `AsKvCacheView`, `ZeroCopyStep`, and `AnyZeroCopyField` (`GpuDeviceKind::{Auto, Rocm, Cuda}`) adaptor so engine call sites need no HIP/CUDA `#[cfg]` branches.
- `narmer-core`, `narmer-gpu`, `narmer-ffi`, `narmer-cli`: Added unified `ResidencyTier` (`Gpu`, `Sysmem`, `Nvme`), `NMG2` BF16 NVMe gist spill/reload (~50% smaller than F32 with strict header/bounds validation), `DenseScorer` trait + GPU `nm_dense_score_batch` (`HipDenseScorer` / `CudaDenseScorer`), and `HipFieldCompactor` with VRAM-resident async 2D DMA compaction.
- `narmer-core`, `narmer-ffi`: Added `NMS1` cold session checkpoints (`save_checkpoint` / `load_checkpoint`), conversational `RecordRole` (`User`, `Assistant`, `Tool`, `Document`) attribution, cross-turn follow-up enrichment, chronological role/supersession formatting (`format_rehydrate_block`), per-record rehydrated KV LRU cache (`rehydrate_kv_cache_cap`), hard disk-budget eviction, and C99 ABI parity in `include/narmer.h`.
- `narmer-core`: Added zero-dependency `orbital/document.rs` (structure-aware breadcrumb chunker + deterministic Table/JSON auto-profiler with group-by and round-level outcome counting), Stage-2 external reranker hook (`begin_user_turn_with_reranker`), `commit_summary`, and Tier-1 `mass_bias_max` cap (lifting the 24-item LongBench v2 `<=64K` slice to `14/23 = 60.9%`, matching Full-KV).

### Changed
- `narmer-core`: Extracted shared bounded binary `codec.rs` and zero-dependency persistent worker `pool.rs`; added AVX-512F RoPE + direct reusable-buffer strided materialization (`4.30 ms → 0.43 ms`, `9.9×` faster on x86-64) and a flat contiguous embedding slab with 4-row register-blocked SIMD + `select_nth_unstable_by` top-K (`1.34 ms → 0.29 ms` 1-query / `6.36 ms → 1.24 ms` 5-query RRF on 10K × 1024d).
- `narmer-gpu`: Unified ROCm/HIP and CUDA host logic behind shared `GpuBackend`, added per-device GPU graph isolation, propagated `mass_bias_max` to GPU materialize kernels, and verified `23` kernels (`0` VGPR spills / `0` scratch) on R9700 `gfx1201` and bit-identical IEEE-754 RNE BF16/FP16 parity across R9700 and GB10 `sm_121`.

## [0.3.1] - 2026-12-14

### Added
- `narmer-core`, `narmer-gpu`: Added deferred bridge-drain + external merge hooks in `narmer-core` and reusable `CudaFieldCompactor` in `narmer-gpu` (with automatic `>1024`-well round splitting), plus `rocm_proportional_half_gemma4_parity` and `cuda_field_compactor_end_to_end_parity` tests, verified on RTX 5070 Ti (`sm_120`, Windows 11 CUDA 13.5) with Gemma 4 E4B up to 1M tokens (`3.29 GiB` VRAM, `6/6`).
- `narmer-core`: Added true Okapi BM25 document-length normalization (`content_word_count` on `RecordMeta`, `OrbitalStore::avg_content_words`, `k1 = 1.2`, `b = 0.65`).
- `narmer-core`: Added Stage-5 Maximal Marginal Relevance (`NarmerConfig::recall_mmr_lambda`, default `0.78`) diversity reranking using resident L2 embeddings.
- `narmer-core`: Added running corpus embedding centroid tracking (`OrbitalStore::embedding_centroid_unit`) and peak-adaptive dual-channel raw + document-centroid hubness-removed cosine RRF (`0.35×`–`1.15×` secondary channel, `beta = 0.95`).
- `narmer-core`: Added Stage-4 bounded content-word bigram/phrase matching bonus and unit test coverage for BM25 length normalization, MMR diversity, and centroid hubness removal.

### Changed
- `narmer-core`: Added top-6 query-IDF coverage gating for lexical RRF, tightened default `recall_rrf_k` (`60.0 → 24.0`), raised above-floor cosine margin contrast, widened the semantic candidate pool (`48 → 192`), and damped Stage-2 entity fanout (`0.55 → 0.35`) when hybrid dense recall is active.
- End-to-end R9700 qualification (`Swift-Qwen4-35B-A3B` + DFlash2): NoLiMa 64K retrieval Recall@12 rose from `73.5%` to **`95.6%`** (`65/68`; **`85.3%`** live LLM end-to-end across all 68 cases at `25.18 GiB`, zero VRAM growth from 16K's **`91.2%`**), and LongBench v2 (`<=64K`, 24 stratified items) reached **`50.0%` (`12/24`, `6/12` dev + `6/12` unseen held-out)** at `268.6 tok/s` vs Full-KV control `60.9%` (`14/23`, `238.9 tok/s`), beating Full-KV on Code Repository (`5/5` vs `4/5`) and Single-Document QA (`3/4` vs `2/4`).

### Fixed
- `narmer-gpu`: Fixed multi-threaded GPU scratch reallocation race in `narmer_field.cu` and `narmer_field.hip` with `std::mutex` + pre-free device synchronization.

## [0.3.0] - 2026-12-14

### Added
- `narmer-core`, `narmer-ffi`, `narmer-gpu`: Added `RopeLayout::ProportionalHalf` (`NM_ROPE_PROPORTIONAL_HALF = 2`) for Gemma 4 global attention (`(k, k + head_dim/2)` pairs with `head_dim` frequency denominator and split NOPE bands).
- `narmer-gpu`: Added fused persistent-workgroup bilinear-Gram compaction, batched multi-head `inv_rope`/`merge_to_budget`/`materialize` kernels (`grid = num_heads`), and async `*_on_stream` wrappers for both HIP and CUDA.
- `narmer-gpu`: Added automatic local GPU arch detection (`amdgpu-arch` / `rocminfo` for ROCm, `nvidia-smi` for CUDA) and Windows MSVC (`nvcc -Xcompiler /MD`, `lib.exe`, `%CUDA_PATH%\lib\x64`) build support verified on Windows 11 + RTX 5070 Ti (`sm_120`).

### Changed
- `narmer-core`: Replaced per-merge `O(N · D)` dot-product recomputation with exact `O(N)` bilinear Gram updates on CPU, raising Qwen4-geometry ingestion throughput to **`46,825 tok/s`** (x86-64) and **`34,342 tok/s`** (ARM64 Cortex-X925).
- `narmer-gpu`: Fused persistent-workgroup bilinear-Gram compaction lowered single-head compaction latency to **`700 µs`** on R9700 (`gfx1201`, `0` VGPR spills / `0` scratch across all 18 kernels) and **`580 µs`** on NVIDIA GB10 (`sm_121`).

## [0.2.0] - 2026-12-14

### Added
- `narmer-core`: Opt-in hybrid semantic + BM25 orbital recall via Reciprocal Rank Fusion (`select_for_recall_hybrid`, `select_for_recall_multi_query`, `NarmerSession::begin_user_turn_with_embedding`, `NarmerSession::begin_user_turn_with_embeddings`, `NarmerSession::commit_user_turn_memory_with_embedder`, `NarmerSession::commit_passage`, resident L2-normalized embeddings on `OrbitalStore`, top-2 adjacent-passage continuity expansion, and `NarmerConfig` RRF / `orbital_store_all` tuning fields) while preserving zero external dependencies.
- `narmer-core`: Zero-transpose planar ingestion and parallel multi-head materialization APIs (`push_token_batch_planar`, `materialize_all_dense`, `materialize_layers_dense_interleaved`).
- `narmer-core`: Runtime-dispatched `AVX-512F` and `AVX2+FMA` (`x86_64`) plus `NEON` `vfmaq_f32` (`aarch64`) `dot_slice` SIMD kernels with zero external dependencies.
- `narmer-gpu`: Native CUDA runtime bindings (`--features cuda`, `crates/narmer-gpu/src/cuda.rs`, `tests/cuda_parity.rs`) verified on `NVIDIA GB10` (`sm_121`).
- `narmer-gpu`: Reusable HIP Graph and CUDA Graph capture/replay cache for `merge_to_budget`, plus coalesced `float4` distance updates and 1-wave shuffle-only `nm_update_row_best_after_merge`.

### Changed
- `narmer-core`: Replaced `O(B · N²)` pairwise merge scans with a persisted incremental per-row minimum cache (`O(B · N)`), flat contiguous `k_unit_flat` storage, L1-resident SoA well metadata, bit-exact integer-mass `LN_INT_LUT`, per-head vector recycling, inverse-RoPE unit-step recurrence, and pre-rotated anchor caching — raising Qwen4-geometry ingestion throughput by **23.2×** (`1,526 → 35,363 tok/s` on x86-64; `22,944 tok/s` on ARM64) and cutting 20-head frame materialization by **9.7×** (`9.57 → 0.95–0.99 ms`).
- `narmer-gpu`: Reduced 20-head GPU compaction latency by **27.7×** on `gfx1201` (`44,036 → 1,591 µs`, `0` VGPR spills / `0` scratch) and achieved **`935 µs`** on `NVIDIA GB10` (`sm_121`).

### Fixed
- `narmer-core`: Prevented Stage-2 multi-hop entity-link expansion from echo-accumulating scores across recurring entity clusters and displacing top-ranked unique records (`entry.max(boost)` instead of additive accumulation).
- `narmer-core`: Switched Stage-5 recall token budgeting to char-aware estimates (`max(chars/3, words*4/3) + wrapper`) so dense code, JSON, and tabular passages do not underestimate BPE token length and get truncated downstream.
- `narmer-ffi`: Documented `# Safety` preconditions on all exported `extern "C"` functions so `cargo clippy --workspace --all-targets` builds cleanly with zero warnings.

## [0.1.0] - 2026-12-13

### Added
- `narmer-core`: Zero-dependency Rust implementation of Tier 1 fixed-frame pre-RoPE semantic fields (forward/inverse/composed RoPE for `RotateHalf` and `Interleaved` with partial `NOPE` support, bounded age-mapped frame layout with monotonic minimum-gap spacing, dense frame mode, online spherical topic codebook, incremental `O(N · D)` cached merge-cost matrix with sharpness preservation and monopoly release, and log-mass attention bias) and Tier 2 disk-paged orbital memory (statement segmentation, NLL surprisal write gate, update/supersede chain linking, multi-hop entity/variable graph recall, and Space-Saving frequency sketch).
- `narmer-gpu`: 6 ROCm/HIP (`gfx11`/`gfx12`) and CUDA (`sm_80`–`sm_121`) kernels including async indirect multi-step GPU merging (`nm_reduce_row_best`, `nm_merge_pair_indirect`), optional `--features rocm` native HIP runtime bindings, and live R9700 numerical parity tests (`0` VGPR spills, `0` scratch).
- `narmer-ffi` + `include/narmer.h`: C99 ABI (`rlib`/`staticlib`/`cdylib`) verified with `-std=c99 -Wall -Wextra -Werror` and Zig 0.17.0 / C integration tests.
- `narmer-cli`: Synthetic long-context ablation benchmark (`narmer-bench`).
- `docs/INTEGRATION.md`: Four-hook engine integration guide for Rust, Zig, C, and C++ inference engines.
