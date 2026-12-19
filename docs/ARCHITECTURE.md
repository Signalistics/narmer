# Narmer Architecture

`narmer` is a two-tier, fixed-memory long-context KV cache and episodic recall library for unmodified LLMs. It requires no fine-tuning, no learned indexer, and no weight modifications, and operates identically on pure-transformer and hybrid (Gated DeltaNet / Mamba / sliding-window + global attention) architectures.

---

## Fixed KV Frame Layout

Global attention KV caches live in a strictly bounded physical buffer (`anchor_cap + frame_span + 1` slots) regardless of true conversation or document length (tested beyond 4.5M tokens):

```text
|<-- anchor -->|<--- gist (Tier 1) --->|<-- recalled (Tier 2) -->|<-- bridge -->|<-- window -->| Q |
0          anchor_len                +gist_cap              +recalled_cap   +bridge_cap     +window_cap
```

| Band | Contents | Lifetime |
| --- | --- | --- |
| **Anchor** | Leading system prompt tokens (never merged or evicted). | Session-long |
| **Gist (Tier 1)** | Attention-mass-weighted merged KV wells holding global document/conversation context. | Compacts continuously in-place |
| **Recalled (Tier 2)** | Ephemeral exact KV tokens rehydrated on-demand for the current user turn. | Replaced per turn |
| **Bridge** | Staging ring between the exact recent window and Tier-1 gist absorption. | Absorbed in batches of `bridge_cap` |
| **Window** | Exact recent tokens immediately preceding the current query position `Q`. | Sliding exact window |

Sliding-window attention layers and linear/recurrent state layers (e.g., Gated DeltaNet in Qwen4, sliding layers in Gemma 4) already consume `O(1)` memory and are left untouched by `narmer`.

---

## Tier 1: Rolling Pre-RoPE Semantic Field

When the exact window overflows into the bridge buffer (`bridge_cap` tokens), Tier 1 compacts those tokens into the fixed `gist_cap` budget per `(global_layer, kv_head)`:

1. **Inverse RoPE to canonical space:** Keys are un-rotated back to position `0` before similarity comparison and merging. Supports `RotateHalf` (Llama/Qwen/Mistral), `Interleaved` (GPT-J/GLM), and `ProportionalHalf` (Gemma 4 global layers), including partial rotary (`rotary_dim < head_dim` / `NOPE` bands) and custom `inv_freq` tables (YaRN/NTK).
2. **Online spherical topic codebook:** Each `(layer, kv_head)` maintains lightweight spherical topic centroids (`num_topics`) to penalize merging keys from unrelated semantic regions (`lambda_topic`, `lambda_focus`).
3. **Bilinear-Gram similarity merging:** Pairs are merged by minimizing a cosine-similarity merge cost regularized by accumulated token mass (`lambda_mass * ln(1 + M_i + M_j)`), attention-read protection (`lambda_read * (r_i + r_j)`), and topic mismatch. An incremental `O(N)` bilinear Gram update + per-row minimum cache avoids `O(N² · D)` rescanning.
4. **Sharpness preservation & monopoly release:** Heavy wells cannot silently overwrite sharper fresh wells (`sharpness_mass_ratio`), and wells that persistently monopolize attention (`monopoly_ema_threshold`, `monopoly_max_steps`) are damped.
5. **Bounded log-mass attention bias:** Each merged well of mass `M_i` carries an additive attention logit bias `min(mass_bias_alpha * ln(M_i), mass_bias_max)` so merged clusters preserve their proportional softmax weight without drowning out exact `mass = 1` rehydrated Tier-2 tokens at `512K–4M+` context.
6. **Forward RoPE remapping & composed window shift:** Surviving wells are mapped into monotonic age-ordered frame positions and forward-rotated; the recent window is shifted cleanly in-place via composed relative RoPE rotation.

---

## Tier 2: Structure-Aware Orbital Memory & Recall

While Tier 1 maintains compressed global continuity in KV space, Tier 2 stores exact text/token records in host RAM (with optional NVMe paging) so specific facts, numbers, code symbols, table rows, and tool schemas survive lossy KV compaction verbatim.

### Ingestion & Structure-Aware Chunking

- **Conversational turns (`RecordRole::{User, Assistant, Tool}`):** Segmented into statements with preceding context spans (`prev_span_max_chars`), gated by token surprisal (`-ln p`) and structural/entity signals (or bypassed via `orbital_store_all`), and automatically linked into chronological update/supersession chains.
- **Large system prompts & tool schemas (`RecordRole::{System, ToolSchema}`):** Overflowing system prompts (`12K–25K+` tokens) are parsed atomically across XML tool tags (`<tools>`, `<tool_definitions>`, `<functions>`, `<available_tools>`, `<tool_declarations>`), JSON/JSONL arrays, Gemini `function_declarations`, and MCP `inputSchema` / `parametersJsonSchema` schemas. A compact `[Tool Directory]` remains resident in the anchor while full schemas live in Tier 2 with cold Turn-1 recall eligibility.
- **Long documents (`RecordRole::Document`):** Automatically profiled and chunked with structural breadcrumbs:
  - **Code repositories & diffs:** Multi-file bundles and `git diff` headers inject `[File: path/to/file.ext]` breadcrumbs and split cleanly on symbol/file boundaries.
  - **Markdown & prose:** Tracks fenced code blocks, flushes heading breadcrumbs (`[Section: ...]`), and handles Unicode/CJK sentence splits (`。！？`), PDF ligatures (`ff/fi/fl/ffi/ffl`), soft hyphens, and fullwidth ASCII.
  - **Structured tables & JSON/JSONL:** Detects comma/semicolon RFC-4180 CSV, TSV, pipe-delimited tables, fixed-width tables, and JSON/JSONL records, attaches column/entity headers to every chunk, and produces deterministic structural summaries (row counts, group-by tallies, numeric ranges).

### Multi-Stage Hybrid Retrieval & Rehydration

On each user turn (`begin_user_turn*`), Tier 2 selects up to `recall_max_records` passages fitting inside `recalled_cap` tokens:

1. **Lexical BM25 + Phrase/Identifier Matching:** Okapi BM25 (`k1 = 1.2`, `b = 0.65`) with Unicode/PDF normalization, camelCase/snake_case identifier sub-token splitting, exact code/ID token boosting, and bounded content-word bigram bonuses.
2. **Dense Semantic Recall (Optional):** Flat contiguous L2-normalized embedding slab scored with 4-row register-blocked SIMD (`AVX-512F` / `AVX2+FMA` / `NEON`) or GPU (`HipDenseScorer` / `CudaDenseScorer`). Fuses raw cosine similarity and document-centroid hubness-removed cosine similarity (`beta = 0.95`) across single or multi-query embeddings.
3. **Reciprocal Rank Fusion (RRF) & Coverage Lifting:** Combines lexical and semantic rankings (`recall_rrf_k = 24.0`), expands multi-hop entity/supersession links (`recall_max_hops`) and adjacent continuation passages, and lifts starved rare entities on multi-entity/comparative queries so no compared entity is dropped before packing.
4. **Document-Centered Incremental MMR Packing:** Selects final passages using incremental `O(K · N · D)` Maximal Marginal Relevance (`recall_mmr_lambda = 0.85`, centered cosine `beta = 0.90`, relaxed for adjacent continuation chunks) with budget-gated marginal-utility stopping (`recall_mmr_min_gain = 0.47`) and char-aware token budgeting.
5. **Rehydration into the Fixed Frame:** The winning passages are formatted chronologically (with role/supersession markers and breadcrumbs), tokenized, and prefilled once into the `recalled` band of the fixed KV frame. A per-record rehydrated KV LRU cache (`recall_kv_cache_cap`) allows engines to reuse KV across consecutive follow-up turns when the same passages are recalled.

---

## Comparison with Sparse Attention and KV Paging

Engineers frequently ask how `narmer` differs from sparse attention (e.g., NSA, MoBA, DeepSeek Sparse Attention / DSA) or host-RAM KV paging:

| Dimension | Native Sparse Attention | Host-RAM KV Paging / Offload | **Narmer** |
| --- | --- | --- | --- |
| **Requires retraining / learned indexer?** | Yes (model must be trained or adapted with the sparse indexer) | No | **No** (works on any unmodified pretrained checkpoint) |
| **VRAM usage vs. context length** | Grows linearly with full KV cache unless also offloaded | Bounded VRAM, but multi-GB host RAM per session | **Strictly fixed VRAM** (`~22–31 MiB` KV per slot up to `4.5M+` tokens) |
| **PCIe traffic per turn / step** | None (KV stays in VRAM) | **Gigabytes** of KV tensors streamed over PCIe | **Kilobytes** (recalled token IDs + small kernel descriptors) |
| **Max practical context on 1× 32 GB GPU** | Limited by full-KV memory + trained RoPE window | Bottlenecked by PCIe bandwidth during decode | **Multi-million tokens** at flat decode speed |
| **Complementary?** | Yes — sparse attention speeds up attention *within* a KV buffer; `narmer` bounds the buffer itself. | — | Can run inside engines with or without sparse/QSA attention kernels. |

---

## PCIe Traffic, GPU Execution, and Multi-GPU Parallelism

### Zero-Copy GPU Tier 1 (Zero KV Bytes Over PCIe)

When wired through `narmer-gpu` (`AnyZeroCopyField` over ROCm/HIP or CUDA), the entire Tier-1 compaction cycle (`ingest -> merge_to_budget -> shift_window -> materialize_gist`) executes directly on the inference engine's live VRAM KV cache device pointers in native `FP32`, `BF16`, or `FP16` (`interleaved` or `head_major` layouts):

- **During decode and compaction:** **0 bytes** of KV cache tensors cross PCIe. Only kilobytes of pointer-table descriptors and merge counts are passed to the GPU kernels.
- **During Tier-2 recall:** Orbital storage holds compact text/token records and 1024-d embeddings in host RAM (not raw KV tensors). On recall, only the selected token IDs (~2,000–3,500 `u32` integers = **~8–16 KB**) cross PCIe; the GPU runs a short scratch prefill ("rehydration", ~300–1,000 ms) to compute their KV directly inside VRAM.
- **During cold session spill (optional):** If idle sessions are spilled to host RAM or NVMe (`ResidencyTier::Nvme`), only the already-compacted Tier-1 gist (tens of MB, or halved with `NMG2` BF16 encoding) is transferred — never a multi-GB full KV cache.

### Tensor Parallelism (TP) and Expert Parallelism (EP)

- **Tensor Parallelism (TP):** Every Tier-1 merge, eviction, attention-mass update, and RoPE shift is strictly independent per `(layer, kv_head)`. Each TP rank compacts its local KV-head slice in VRAM with **zero cross-GPU collective communication** (no AllReduce or AllGather). Rank 0 runs the Tier-2 orbital controller and broadcasts the compact turn frame plan (recalled token IDs + band lengths) so all ranks remain in lockstep. When `num_kv_heads < TP`, ranks holding replicated KV heads execute the same deterministic compaction kernel locally.
- **Expert Parallelism (EP) & DP-Attention:** `narmer` never touches MoE routers, expert weights, or EP All-to-All dispatch/combine paths. By reducing per-slot KV memory from gigabytes to ~22–31 MiB, `narmer` allows EP clusters to serve far higher concurrent batch sizes, keeping routed experts saturated. In mixed continuous batching, feeding Tier-2 rehydration through chunked prefill (e.g., 256–512 tokens/step) avoids decode jitter and EP barrier imbalance.

---

## Binary Formats & Persistence

- **`NMS1` Cold Session Checkpoints (`save_checkpoint` / `load_checkpoint`):** Atomic temp-file + rename binary snapshot capturing full Tier-1 field state, Tier-2 orbital store metadata, inverted/entity/tool-schema indices, `[Tool Directory]`, and spill references with strict header/version/bounds validation.
- **`NMG2` NVMe Gist Spill (`gist_spill_bf16 = true`):** Atomic BF16-encoded Tier-1 gist pool spill/reload (~50% smaller than F32) with `k_norm` recomputation on reload and stale-flag error guards.
