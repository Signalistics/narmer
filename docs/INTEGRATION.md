# Engine Integration Guide

`narmer` manages only the global full-attention layers of a transformer. Sliding-window attention layers (for example Gemma 4) and linear/recurrent layers (for example Gated DeltaNet in Qwen hybrid architectures) already have constant-size state and remain untouched.

## Four-Hook Integration Contract

| Hook | When called | What the engine passes | What `narmer` returns / does |
| --- | --- | --- | --- |
| 1. Anchor & Token Push | Prefill / decode on global layers | `(K_post, V, stored_pos, token_id)` | Buffers recent window; batch-absorbs bridge via inverse RoPE + centroid merge |
| 2. Frame Materialize | Before global attention | `(layer, kv_head)` | Fixed-size `(K_frame, V_frame, attn_bias)` + pinned `query_pos` |
| 3. Turn Begin & Rehydrate | Before feeding user prompt | `user_text`, scratch-slot `rehydrate` callback | Selects orbital records, rebuilds `[sys][prev_span][stmt]` K/V into `[recalled pool]` |
| 4. Turn Memory Commit | After prefilling user prompt | `turn_text`, per-token NLL `-ln p(tok)` | Applies surprisal/factual write gates, updates supersede links, pages cold records to disk |

## Rust Integration (Tessera, Hipfire)

Add `narmer-core` and `narmer-gpu` as path or git dependencies:

```toml
[dependencies]
narmer-core = { path = "../narmer/crates/narmer-core" }
narmer-gpu  = { path = "../narmer/crates/narmer-gpu" }
```

Implement `narmer_core::Rehydrator` using an ephemeral KV slot sharing the loaded model weights (for example Tessera `--slots 2 --reuse-prefix`, where slot 1 reuses the cached system prompt prefix while rehydrating `[prev_span][statement]`).

For GPU-side field updates without host KV round-trips, JIT-compile `narmer_gpu::NARMER_COMMON_H` + `NARMER_HIP_SRC` (ROCm `hiprtc`) or `NARMER_CUDA_SRC` (CUDA `nvrtc`), or link the native Rust crates directly via `--features rocm` or `--features cuda` (using the batched multi-head `*_batched` and async `*_on_stream` entry points to run `inv_rope` → `merge_to_budget` → `materialize` in 3 launches across all heads).

RoPE layouts supported across Rust, C99 FFI, and HIP/CUDA kernels: `RotateHalf` (Llama/Qwen), `Interleaved` (GPT-NeoX/RoFormer), and `ProportionalHalf` (Gemma 4 split-NOPE global layers).

## C / C++ / Zig Integration (TensorFold)

Build the static or shared library:

```bash
cargo build --release -p narmer-ffi
```

Include `include/narmer.h` directly in C or C++ (`#include "narmer.h"`), or declare the `extern "c"` ABI symbols matching `include/narmer.h` in Zig, and link `target/release/libnarmer_ffi.a` (plus `libgcc_s` on Linux when linking the static Rust archive into a Zig binary).

## Attention Kernel Change (1 Line)

Inside the global-attention score accumulation loop (`q · k * scale`), add the per-slot bias:

```c
score = dot(q, k) * scale + attn_bias[k_slot];
```

Exact slots (`anchor`, `recalled`, `bridge`, `window`) carry `0.0f`; merged gist wells carry `fminf(mass_bias_alpha * logf(mass), mass_bias_max)`.

## Production Recipe (1M–4M Context Without Decode Slowdown)

These practices produced the `64K → 4M` results (flat VRAM, `277–290 tok/s` with speculative decoding on R9700, `3,400–4,870 tok/s` end-to-end 1M ingestion, `58–98 ms` recall) on unmodified hybrid transformers:

1. **Zero-copy decode loop & planar batch I/O:** Never pull KV from GPU per generated token. Ensure headroom before starting generation (`slot_pos + max_new_tokens < frame_ctx`), run the engine's native GPU decode loop at full speed, and call `session.push_token_batch_planar(...)` with reusable host staging buffers (avoiding repeated multi-MB `mmap`/`munmap` allocations) when headroom runs low. On multi-core hosts, overlap `push_token_batch_planar` on a background thread with GPU prefill in Slot 0 headroom.
2. **Parallel dense frame materialization (`materialize_layers_dense_interleaved_into`):** Materializes all `(layer, kv_head)` frames in parallel directly into caller-owned reusable per-layer `[slot][kv_head][head_dim]` buffers using a persistent worker pool and SIMD RoPE, avoiding intermediate frame copies and repeated multi-MB page faults (`~0.43 ms` for 20 heads × 704 slots on x86-64 AVX-512F). Skip immutable `[anchor]` (and unchanged `[gist]`) rows on GPU writes.
3. **100% Zero-Copy GPU-to-GPU KV Compaction (`AnyZeroCopyField` / `ZeroCopyField`):** Use the backend-agnostic `AnyZeroCopyField::new(cfg, GpuDeviceKind::Auto)` (or `Box<dyn ZeroCopyField>`) so engine code stays completely free of HIP/CUDA `#[cfg]` branches. Pass the engine's raw per-layer KV cache device pointers (`FP32`, `BF16`, or `FP16`, interleaved `[slot, kv_head, head_dim]` or head-major `[kv_head, slot, head_dim]`) via `KvCacheView` (or implement `AsKvCacheView` on your KV container) to `field.step_on_stream(&kv, &step, stream)`. Inverse-RoPE ingest, fused bilinear-Gram compaction, composed-RoPE window shifting (automatically overlap-safe), and forward-RoPE gist materialization all execute asynchronously on the engine's stream with **0 bytes of K/V crossing PCIe** (`~746–760 µs` full cycle on R9700, `~1.01–1.11 ms` on GB10 for 20 heads × 256d). See `crates/narmer-gpu/examples/zero_copy_bench.rs`. For engines keeping a host-side `SemanticField`, pair `push_token_batch_planar_deferred` with `HipFieldCompactor::compact_field_resident` / `CudaFieldCompactor::compact_field_resident` (`~1.12 ms` on R9700).
4. **Joint single-pass scratch-slot rehydration with prefix snapshot reuse & LRU KV cache:** Capture the recurrent/KV state of `[system_prompt]` on Slot 1 once, then before each user turn restore that snapshot and prefill the selected chronological orbital statements (`format_rehydrate_block(&jobs)` emits `[Day N | Role]` and `[SUPERSEDED]` headers) in one headless pass (`lm_head` skipped). Configure `rehydrate_kv_cache_cap` to reuse previously rehydrated per-record KV tensors across turns without re-prefilling, and tag assistant/tool turns with `commit_assistant_turn_memory` / `commit_tool_output_memory` for full conversational memory.
5. **Hybrid architectures (DeltaNet / SSM / sliding-window):** Manage only the global full-attention layers. Leave recurrent and sliding-window layers untouched in their native O(1) state, and seal any open chunked recurrent stream before rewinding global KV positions during compaction.
6. **Cold session checkpoints & BF16 NVMe spill:** Call `session.save_checkpoint(path)` and `NarmerSession::load_checkpoint(path, orbital_path)` to persist and cold-restore the full Tier 1 KV field, Tier 2 orbital index/embeddings, frequency sketch, and turn state (`NMS1` format). Enable `ResidencyTier::Nvme` to spill gist wells to disk in BF16 (`NMG2`, ~50% smaller with exact header/bounds validation).
7. **Recommended frame budget:** `frame_ctx = 2,048` to `4,096` (`anchor_cap = 128`, `gist_cap = 384`, `recalled_cap = 384`, `bridge_cap = 96`, `window_cap = 256`–`512`, `recall_max_records = 8`) keeps memory flat across `1M–4M` tokens with minimal compaction overhead. For dense multi-passage document QA (such as LongBench v2), `recalled_cap = 3,584` inside `frame_ctx = 10,240` accommodates 8–10 overlapping 1,200-char passages without truncating code or tables.

## Optional Hybrid Semantic + BM25 Recall

`narmer-core` stays zero-dependency while allowing host engines to fuse dense semantic embeddings with lexical BM25 and multi-hop entity recall via Reciprocal Rank Fusion (RRF):

- **Indexing:** Call `NarmerSession::commit_user_turn_memory_with_embedder` (single batched callback per turn) or `NarmerSession::commit_passage` (for pre-chunked newline-preserving document passages) to attach optional dense vectors alongside each orbital record. Vectors are L2-normalized and stored resident in `OrbitalStore`.
- **Single- and multi-query recall:** Call `NarmerSession::begin_user_turn_with_embedding` for standard turns, or `NarmerSession::begin_user_turn_with_embeddings` / `narmer_core::orbital::select_for_recall_multi_query` to fuse weighted dense sub-queries (for example, question + multiple-choice options) alongside lexical BM25 and gentle top-2 adjacent-passage continuity. When no embeddings are present, recall falls back transparently to pure lexical BM25 + entity graph scoring.
- **Configuration:** Tune fusion and selection behavior on `NarmerConfig` via `mode` (`FieldAndOrbital`, `StreamingAndOrbital`, `FieldOnly`, `StreamingBaseline`), `recall_rrf_k`, `recall_lexical_weight`, `recall_semantic_weight`, `recall_min_semantic_cosine`, `recall_mmr_lambda`, `recall_mmr_min_gain` (budget-gated marginal-utility stopping on large recall budgets), and `orbital_store_all`. When integrating sparse-attention models (such as Qwen4 QSA), raise `indexer_budget` to cover the fixed `narmer` frame length so compaction never triggers sparse selection over stale pre-compaction indexer keys.

## Zero-Copy GPU-to-GPU Integration (`AnyZeroCopyField`)

Engines running native `FP32`, `BF16`, or `FP16` KV caches on ROCm/HIP or CUDA can avoid host KV copies and `#[cfg]` backend branching by using `AnyZeroCopyField` (or `Box<dyn ZeroCopyField>`):

```rust
use narmer_gpu::{
    AnyZeroCopyField, GpuDeviceKind, KvCacheLayout, KvCacheView, KvDtype, ZeroCopyField,
    ZeroCopyStep,
};

let mut field = AnyZeroCopyField::new(cfg, GpuDeviceKind::Auto)?;
let layout = KvCacheLayout::interleaved(num_kv_heads, head_dim, KvDtype::Bf16);
let kv = KvCacheView::new(&layer_k_ptrs, &layer_v_ptrs, layout)
    .with_attn_bias(attn_bias_dev_ptr, max_slots);

// One async cycle on the engine's stream (0 bytes of K/V across PCIe):
// ingest evicted slots -> compact in VRAM -> shift window -> materialize gist wells.
let (merges, active_wells) = unsafe {
    field.step_on_stream(
        &kv,
        &ZeroCopyStep {
            evict_slot_start: 512,
            evict_count: 96,
            evict_stored_pos_start: 512.0,
            evict_true_pos_start: 512,
            gist_dst_slot: 128,
            gist_dst_pos_start: 128.0,
            window_src_slot: 608,
            window_dst_slot: 512,
            window_count: 256,
            window_delta_pos: -96.0,
            focus_topic: None,
        },
        stream,
    )?
};
```

Engines using head-major KV caches (`[num_kv_heads, max_slots, head_dim]`) construct `KvCacheLayout::head_major(max_slots, head_dim, dtype)`. Custom KV cache structs can implement `AsKvCacheView` once to pass `&engine_kv.as_kv_cache_view()`. See `crates/narmer-gpu/examples/zero_copy_bench.rs` for a complete runnable example.

## Cold Session Checkpoints & Conversational Memory

- **Save & restore (`NMS1`):** `session.save_checkpoint(path)` and `NarmerSession::load_checkpoint(path, orbital_path)` (C99 ABI: `nm_session_save_checkpoint` / `nm_session_load_checkpoint`) atomically serialize and cold-restore the full Tier 1 KV field, Tier 2 orbital index (including `ToolSchema` identifier sub-token indices and `[Tool Directory]`), embeddings, frequency sketch, and turn metadata.
- **Role attribution & follow-up recall:** Record assistant and tool outputs alongside user turns via `commit_assistant_turn_memory` / `commit_tool_output_memory` (C99 ABI: `nm_session_commit_turn_memory_with_role`). Short referential follow-ups automatically borrow recent entity/content context during recall, and `narmer_core::format_rehydrate_block(&jobs)` formats selected records chronologically with `[Day N | Role]` and `[SUPERSEDED]` headers.
- **Rehydrated KV LRU cache:** Set `NarmerConfig::recall_kv_cache_cap` to cache per-record rehydrated KV tensors across consecutive turns and skip redundant scratch-slot prefill.
- **NVMe gist spill safety (`v0.6.0`):** When Tier-1 gist wells are spilled to NVMe (`spill_gist_to_nvme`), C99 materialization entry points (`nm_session_materialize_*`) return `NM_ERR_IO` until reloaded (`reload_gist_from_nvme`), and all exported C ABI entry points are wrapped in panic-safe `catch_unwind` boundaries.

## Large System Prompts & Agentic `<tools>` Schemas (`system_len >> anchor_cap`)

Agentic coding harnesses routinely send `12K–25K` tokens of `system`/`developer` instructions and tool schemas—far larger than `anchor_cap` (`64–128`) or even `frame_ctx` (`1,536–4,096`). If tokens past `anchor_cap` are streamed into Tier-1 gist centroids without Tier-2 indexing, exact tool identifiers and JSON parameter schemas are lost on Turn 1.

When `system_tokens.len() > anchor_cap`:

1. **Index the overflow before Turn 1:** Call `session.commit_system_overflow(overflow_text, anchor_cap as u64)` (or `commit_system_overflow_with_embedder` for dense semantic recall; C99 ABI: `nm_session_commit_system_overflow` / `nm_session_commit_tool_schema`). Narmer parses XML tool wrappers (`<tools>`, `<tool_definitions>`, `<functions>`, `<available_tools>`, `<tool_declarations>`), JSON/JSONL arrays, Gemini `function_declarations`, and MCP `inputSchema` / `parametersJsonSchema` objects atomically as `RecordRole::ToolSchema` (never splitting mid-schema) and splits remaining prose on markdown headings (respecting fenced code blocks) as `RecordRole::System`, bypassing surprisal write gates.
2. **Pin a compact tool directory (recommended):** Call `session.tool_directory(max_chars)` (C99: `nm_session_tool_directory`) to obtain a compact one-line-per-tool summary (`Available tools:\n- bash: ...`) that fits inside `[anchor]`, preventing pretraining tool-name hallucination while Tier 2 rehydrates full JSON parameter schemas on demand.
3. **Run Turn-1 recall before decoding the first user turn:** Call `session.set_true_len(prefilled_prompt_tokens)` and `session.begin_user_turn*` on Turn 1. Spilled `ToolSchema` and `System` records are eligible immediately on Turn 1 and on every subsequent turn. Set `recalled_cap >= 512` (or `1024`) when serving verbose OpenAI/MCP tool schemas so 2–4 full schemas fit verbatim in `[recalled]`.

---

See also: [Architecture](ARCHITECTURE.md) · [Configuration & Tuning](CONFIGURATION.md) · [Benchmarks](BENCHMARKS.md) · [Changelog](../CHANGELOG.md).
