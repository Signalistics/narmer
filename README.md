# narmer

Engine-agnostic fixed-memory long-context KV cache library in Rust with a C99 ABI and ROCm/HIP + CUDA kernels. Named after the Narmer Palette.

`narmer` replaces linearly growing global-attention KV caches in unmodified, pretrained transformers with a constant-size resident frame paired with a compact text-backed orbital memory and on-demand KV rehydration:

1. **Tier 1 — Fixed-Frame Semantic Field (`narmer-core`, `narmer-gpu`):**
   Exposes a fixed-shape KV frame `[anchor][gist wells][recalled pool][bridge][window]` per global attention layer (sliding-window and linear/recurrent layers such as Gated DeltaNet remain untouched). Tokens leaving the exact recent window are inverse-rotated back to pre-RoPE space, filtered for attention sinks, merged into mass-weighted centroids guided by cosine similarity, attention activity, and an online spherical topic codebook, and re-positioned into a bounded read-position frame with a log-mass attention logit bias (`α · ln(M)`).
2. **Tier 2 — Disk-Paged Orbital Memory and Joint KV Rehydration (`narmer-core::orbital`):**
   Retains high-surprisal and factual statements as plain text alongside their preceding context span and automatic update/supersede links under bounded RAM and disk budgets. Before each user turn, IDF/BM25 lookup and multi-hop entity/variable graph expansion select relevant records, which the host engine re-prefills chronologically in a scratch slot sharing loaded model weights and injects directly into the ephemeral `[recalled pool]` KV band without modifying the visible prompt.

## Live GPU Benchmarks (`AMD Radeon AI PRO R9700`, `gfx1201`)

Measured on an unmodified `Qwen3.8-27B` hybrid checkpoint (`16` global causal GQA layers managed by `narmer`, `48` Gated DeltaNet layers untouched, `kv=bf16`, `rotary=64`, `head_dim=256`, greedy decoding with thinking enabled) running inside Tessera with a fixed **`1,536`-token** physical KV buffer across a 6-task long-context suite (early needle, mid needle, rack serial multi-key, 2-hop variable tracking `VAR_ALPHA → VAR_BETA → VAR_GAMMA`, current superseded quote, and original historical quote):

| Mode | True Tokens | Physical KV | VRAM | Field Resident | Full BF16 KV Equiv | KV Compression | Orbital RAM / Disk | Decode Avg | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `StreamingBaseline` | 4,805 | 1,536 | 9.58 GiB | 21.36 MB | 300.31 MB | 14.1× | 0 / 0 KB | 24.3 tok/s | **1 / 6** |
| `FieldOnly` (Tier 1 only) | 4,864 | 1,536 | 9.58 GiB | 46.73 MB | 304.00 MB | 6.5× | 0 / 0 KB | 15.8 tok/s | **0 / 6** |
| `FieldAndOrbital` | 4,723 | 1,536 | 9.58 GiB | 50.23 MB | 295.19 MB | 5.9× | 49.2 / 0.0 KB | 19.9 tok/s | **6 / 6** |
| `FieldAndOrbital` | 16,413 | 1,536 | 9.58 GiB | 51.42 MB | 1,025.81 MB | 19.9× | 74.3 / 89.3 KB | 19.6 tok/s | **6 / 6** |
| `FieldAndOrbital` | 32,049 | 1,536 | 9.58 GiB | 51.36 MB | 2,003.06 MB | 39.0× | 82.2 / 228.8 KB | 19.4 tok/s | **6 / 6** |
| `FieldAndOrbital` | **63,915** | **1,536** | **9.58 GiB** | **51.11 MB** | **3,994.69 MB** | **78.2×** | **98.4 / 508.4 KB** | **19.4 tok/s** | **6 / 6** |

### GPU Kernel Verification (`gfx1201` / ROCm)

- **Static ISA audit (`gpu-survey` on `kernels/narmer_field.hip`):** `6` kernels (`nm_inv_rope_bridge`, `nm_pairwise_merge_cost_rows`, `nm_reduce_row_best`, `nm_merge_pair_in_place`, `nm_merge_pair_indirect`, `nm_materialize_frame_rope`), `2,466` instructions, **`0` spilling kernels, `0` scratch, `0` ≥200 VGPR**.
- **Numerical parity (`cargo test -p narmer-gpu --features rocm`):** `inv_rope` max abs error `1.79e-7`, `materialize_frame` max abs error `1.19e-7`, exact mass conservation across async multi-step GPU merging.
- **CPU fallback throughput (`narmer-bench`, single thread, 3 global layers × 128 dim):** `7,216 tok/s` via persistent incremental `O(N · D)` cosine-distance caching.

## Workspace Layout

- `crates/narmer-core`: Zero-dependency pure Rust core (RoPE forward/inverse/composed shifts for `RotateHalf` and `Interleaved` + partial `NOPE` dims, bounded frame planner, incremental centroid merger, online spherical topic codebook, surprisal-gated orbital memory, multi-hop recall, Space-Saving frequency sketch, session orchestrator).
- `crates/narmer-gpu`: ROCm/HIP (`gfx11`/`gfx12`) and CUDA (`sm_80`–`sm_121`) GPU kernel sources, launch geometry helpers, and optional `--features rocm` native HIP runtime bindings.
- `crates/narmer-ffi`: C99 ABI (`libnarmer_ffi.a` / `libnarmer_ffi.so`) matching `include/narmer.h` for Zig, C, and C++ inference engines.
- `crates/narmer-cli`: Synthetic long-context verifier and ablation benchmark (`narmer-bench`).
- `include/narmer.h`: Standalone C99 public header (`nm_*` / `Nm*`).
- `kernels/`: Standalone `.hip` and `.cu` kernel sources (`narmer_common.h`, `narmer_field.hip`, `narmer_field.cu`).
- `docs/INTEGRATION.md`: Engine integration guide for Rust, Zig, C, and C++ runtimes.

## Building and Testing

```bash
# Pure Rust workspace tests (zero external crate dependencies)
cargo test --workspace

# Live ROCm/HIP GPU kernel build and parity tests (set NARMER_HIP_ARCH as needed, default gfx1201)
cargo test -p narmer-gpu --features rocm

# Release C99 static/shared libraries for Zig, C, and C++ engines
cargo build --release -p narmer-ffi

# Synthetic long-context throughput and memory benchmark
cargo run --release -p narmer-cli -- --tokens 32768 --layers 3 --head-dim 128 --gist-cap 128
```

## References and Attribution

`narmer` is an independent clean-room implementation written from scratch in Rust, C99, HIP, and CUDA, drawing on published fixed-budget KV merging, pre-RoPE position remapping, surprisal-gated episodic memory, and contextual KV rehydration literature:

- W. Cui & M. Xu, *AsymKV: Homogeneous Keys, Heterogeneous Values* (NeurIPS 2025) and L. Liu et al., *KVSlimmer* (2026).
- X. Liu et al., *ReAttention: Training-Free Infinite Context with Finite Attention Scope* (ICLR 2025).
- Z. Fountas et al., *EM-LLM: Human-inspired Episodic Memory for Infinite Context LLMs* (ICLR 2025).
- J. Yao et al., *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion* (2024).
- D. Bolya et al., *Token Merging: Your ViT but Faster* (ICLR 2023).
- Curtis Siemens, *Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models*, arXiv:2612.17084 (2026).

`narmer` is not affiliated with, sponsored by, or endorsed by any of the authors, organizations, hardware vendors, or model providers referenced above. All product names and trademarks are the property of their respective owners. This software is provided under the MIT License for research and engineering use without warranty of any kind, including non-infringement.

## License

MIT License — Copyright (c) 2026 Signalistics.
