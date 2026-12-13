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
