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

For GPU-side field updates without host KV round-trips, JIT-compile `narmer_gpu::NARMER_COMMON_H` + `NARMER_HIP_SRC` (ROCm `hiprtc`) or `NARMER_CUDA_SRC` (CUDA `nvrtc`).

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

## Production Recipe (1M–2M Context Without Decode Slowdown)

These five practices are what produced the `4K → 2M` results (`103 tok/s`, flat VRAM, `78–100 ms` recall) on unmodified hybrid transformers:

1. **Zero-copy decode loop:** Never pull KV from GPU per generated token. Ensure headroom before starting generation (`slot_pos + max_new_tokens < frame_ctx`), run the engine's native GPU decode loop at full speed, and call `session.push_token_batch(...)` once after the turn finishes (or when headroom runs low).
2. **Dense contiguous frame mode (`materialize_head_dense`):** Pins `query_pos == frame.len` so engines with contiguous KV arrays receive exact relative RoPE distances (`1..W`) with zero padding slots.
3. **Joint single-pass scratch-slot rehydration:** Before each user turn, prefill `[system_prompt]` followed by all selected chronological orbital statements (`[Day N] ...`) together in a single scratch-slot pass sharing the loaded weights (for example `std::mem::swap` of a tiny `768`-token scratch state, or Slot 1 with prefix reuse). Prefilling them jointly lets later updates attend to earlier superseded statements while amortizing the system prompt.
4. **Hybrid architectures (DeltaNet / SSM / sliding-window):** Manage only the global full-attention layers. Leave recurrent and sliding-window layers untouched in their native O(1) state, and seal any open chunked recurrent stream before rewinding global KV positions during compaction.
5. **Recommended frame budget:** `frame_ctx = 1,792` (`anchor_cap = 128`, `gist_cap = 384`, `recalled_cap = 384`, `bridge_cap = 96`, `window_cap = 256`, `recall_max_records = 8`) gives generous multi-fact recall capacity and ~500+ tokens of zero-copy decode headroom while staying below sparse-attention indexer thresholds (`2,048`) so global attention remains exact dense attention over every slot.

## Optional Hybrid Semantic + BM25 Recall

`narmer-core` stays zero-dependency while allowing host engines to fuse dense semantic embeddings with lexical BM25 and multi-hop entity recall via Reciprocal Rank Fusion (RRF):

- **Indexing:** Call `NarmerSession::commit_user_turn_memory_with_embedder` (single batched callback per turn) or `NarmerSession::commit_passage` (for pre-chunked document passages) to attach optional dense vectors alongside each orbital record. Vectors are L2-normalized and stored resident in `OrbitalStore`.
- **Recall:** Call `NarmerSession::begin_user_turn_with_embedding` (or `narmer_core::orbital::select_for_recall_hybrid`) with an optional query embedding. When no embeddings are present, recall falls back transparently to pure lexical BM25 + entity graph scoring.
- **Configuration:** Tune fusion behavior on `NarmerConfig` via `recall_rrf_k`, `recall_lexical_weight`, `recall_semantic_weight`, `recall_min_semantic_cosine`, and `orbital_store_all`.
