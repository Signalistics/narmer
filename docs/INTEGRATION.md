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

Exact slots (`anchor`, `recalled`, `bridge`, `window`) carry `0.0f`; merged gist wells carry `mass_bias_alpha * logf(mass)`.

## Production Recipe (1M–4M Context Without Decode Slowdown)

These practices produced the `64K → 4M` results (flat VRAM, `277–290 tok/s` with speculative decoding on R9700, `3,400–4,870 tok/s` end-to-end 1M ingestion, `58–98 ms` recall) on unmodified hybrid transformers:

1. **Zero-copy decode loop & planar batch I/O:** Never pull KV from GPU per generated token. Ensure headroom before starting generation (`slot_pos + max_new_tokens < frame_ctx`), run the engine's native GPU decode loop at full speed, and call `session.push_token_batch_planar(...)` with reusable host staging buffers (avoiding repeated multi-MB `mmap`/`munmap` allocations) when headroom runs low. On multi-core hosts, overlap `push_token_batch_planar` on a background thread with GPU prefill in Slot 0 headroom.
2. **Parallel dense frame materialization (`materialize_layers_dense_interleaved`):** Materializes all `(layer, kv_head)` frames in parallel with `query_pos == frame.len` and returns per-layer `[slot][kv_head][head_dim]` buffers ready for direct upload, skipping immutable `[anchor]` (and unchanged `[gist]`) rows on GPU writes.
3. **Joint single-pass scratch-slot rehydration with prefix snapshot reuse:** Capture the recurrent/KV state of `[system_prompt]` on Slot 1 once, then before each user turn restore that snapshot and prefill only the selected chronological orbital statements (`[Day N] ...` or a single grouped passage block for documents) in one headless pass (`lm_head` skipped). Prefilling them jointly lets later updates attend to earlier superseded statements while amortizing the system prompt.
4. **Hybrid architectures (DeltaNet / SSM / sliding-window):** Manage only the global full-attention layers. Leave recurrent and sliding-window layers untouched in their native O(1) state, and seal any open chunked recurrent stream before rewinding global KV positions during compaction.
5. **Recommended frame budget:** `frame_ctx = 2,048` to `4,096` (`anchor_cap = 128`, `gist_cap = 384`, `recalled_cap = 384`, `bridge_cap = 96`, `window_cap = 256`–`512`, `recall_max_records = 8`) keeps memory flat across `1M–4M` tokens with minimal compaction overhead. For dense multi-passage document QA (such as LongBench v2), `recalled_cap = 3,584` inside `frame_ctx = 10,240` accommodates 8–10 overlapping 1,200-char passages without truncating code or tables.

## Optional Hybrid Semantic + BM25 Recall

`narmer-core` stays zero-dependency while allowing host engines to fuse dense semantic embeddings with lexical BM25 and multi-hop entity recall via Reciprocal Rank Fusion (RRF):

- **Indexing:** Call `NarmerSession::commit_user_turn_memory_with_embedder` (single batched callback per turn) or `NarmerSession::commit_passage` (for pre-chunked newline-preserving document passages) to attach optional dense vectors alongside each orbital record. Vectors are L2-normalized and stored resident in `OrbitalStore`.
- **Single- and multi-query recall:** Call `NarmerSession::begin_user_turn_with_embedding` for standard turns, or `NarmerSession::begin_user_turn_with_embeddings` / `narmer_core::orbital::select_for_recall_multi_query` to fuse weighted dense sub-queries (for example, question + multiple-choice options) alongside lexical BM25 and gentle top-2 adjacent-passage continuity. When no embeddings are present, recall falls back transparently to pure lexical BM25 + entity graph scoring.
- **Configuration:** Tune fusion behavior on `NarmerConfig` via `recall_rrf_k`, `recall_lexical_weight`, `recall_semantic_weight`, `recall_min_semantic_cosine`, and `orbital_store_all`.
