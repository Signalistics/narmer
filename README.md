<p align="center">
  <img src="assets/narmer-logo-transparent.png" alt="narmer logo" width="140" />
</p>

<h1 align="center">narmer</h1>

<p align="center">
  Fixed-memory long-context KV cache library for unmodified LLMs.<br/>
  Zero-dependency Rust · C99 ABI · ROCm/HIP &amp; CUDA kernels.
</p>

---

Standard LLM KV caches grow linearly with conversation length until decode slows down or VRAM runs out. `narmer` keeps global-attention KV caches at a fixed size (for example, `1,536` tokens) all the way past **1,000,000 tokens** with no retraining or weight changes.

## How It Works

- **Fixed-size KV cache:** Keeps your system prompt and recent tokens exact, while merging older tokens into compact slots inside a fixed buffer. Sliding-window and linear/recurrent layers stay untouched.
- **Exact text memory:** Saves high-signal facts, IDs, and updates in a compact RAM + disk store so exact details survive compression.
- **On-demand recall:** On each user turn, relevant records are re-prefilled using the already-loaded model weights and injected into a small recall band inside the KV cache — without altering the visible prompt.

## Benchmarks (`AMD Radeon AI PRO R9700`, 32 GiB)

Head-to-head on unmodified `Swift-Qwen4-35B-A3B` (`kv=bf16`, plain decode, 6-task long-context recall, 2-hop variable tracking, and update/history suite):

| Context | Mode | KV Cache Size | VRAM | Decode Speed | Score |
| ---: | --- | ---: | ---: | ---: | :---: |
| 4K | Full KV (baseline) | 100.5 MB | 20.12 GiB | 75.2 tok/s | 5 / 6 |
| 4K | **narmer (`1,536` slots)** | **16.2 MB (5.8× smaller)** | **20.07 GiB** | **76.2 tok/s** | **6 / 6** |
| 32K | Full KV (baseline) | 635.1 MB | 20.84 GiB | 74.2 tok/s | 6 / 6 |
| 32K | **narmer (`1,536` slots)** | **17.2 MB (36.4× smaller)** | **20.07 GiB** | **76.3 tok/s** | **6 / 6** |
| 64K | Full KV (baseline) | 1,251.0 MB | 21.56 GiB | 71.7 tok/s | 6 / 6 |
| 64K | **narmer (`1,536` slots)** | **17.3 MB (72.2× smaller)** | **20.07 GiB** | **76.2 tok/s (+6.3%)** | **6 / 6** |
| 128K | Full KV (baseline) | 2,499.7 MB | 23.01 GiB | 66.6 tok/s | 6 / 6 |
| 128K | **narmer (`1,536` slots)** | **17.2 MB (145.2× smaller)** | **20.07 GiB** | **75.7 tok/s (+13.7%)** | **6 / 6** |
| 256K | Full KV (baseline) | 4,981.6 MB | 25.90 GiB | 62.7 tok/s | 6 / 6 |
| 256K | **narmer (`1,536` slots)** | **15.6 MB (318.8× smaller)** | **20.07 GiB** | **76.4 tok/s (+21.9%)** | **6 / 6** |
| 512K | Full KV (baseline) | — | **OOM** | — | — |
| 512K | **narmer (`1,536` slots)** | **16.9 MB (590.2× smaller)** | **20.07 GiB** | **76.3 tok/s** | **6 / 6** |
| **1M** | Full KV (baseline) | ~20.0 GB | **OOM (~40 GiB)** | — | — |
| **1M** | **narmer (`1,536` slots)** | **15.7 MB (1,272.7× smaller)** | **20.07 GiB** | **76.1 tok/s** | **6 / 6** |

Across all seven lengths (`4K` to `1,021,651` tokens), `narmer` scored **42/42 (100%)** with flat `20.07 GiB` VRAM, zero decode slowdown, and `128–142 ms` average recall latency. On unmodified `Qwen3.8-27B` (`4K`–`64K`), `narmer` scored **24/24** while compressing a `3.99 GB` KV cache into `51.1 MB` (**78.2× smaller**) at flat `9.58 GiB` VRAM.

## Quickstart

```bash
# Pure Rust tests (zero external dependencies)
cargo test --workspace

# ROCm/HIP kernel build and GPU parity test (default gfx1201; override via NARMER_HIP_ARCH)
cargo test -p narmer-gpu --features rocm

# Build C99 static/shared library for C, C++, or Zig engines
cargo build --release -p narmer-ffi

# Synthetic long-context CPU benchmark
cargo run --release -p narmer-cli -- --tokens 32768
```

## Technical Details

### Workspace Layout

- `crates/narmer-core`: Zero-dependency Rust core (Tier 1 fixed-frame KV manager + Tier 2 disk-paged orbital memory, multi-head parallel batch absorption).
- `crates/narmer-gpu` & `kernels/`: ROCm/HIP (`gfx11`/`gfx12`) and CUDA (`sm_80`–`sm_121`) GPU kernels and optional native HIP bindings (`--features rocm`).
- `crates/narmer-ffi` & `include/narmer.h`: C99 ABI (`libnarmer_ffi.a` / `libnarmer_ffi.so`) verified with `-std=c99 -Wall -Wextra -Werror`.
- `crates/narmer-cli`: Synthetic long-context verifier and throughput benchmark (`narmer-bench`).
- `docs/INTEGRATION.md`: Four-hook engine integration guide for Rust, Zig, C, and C++ runtimes.

### Architecture & Kernel Verification

- **Fixed KV frame layout:** `[anchor][gist][recalled][bridge][window]` per global attention layer, with inverse/forward/composed RoPE (`RotateHalf` and `Interleaved`, including partial rotary / `NOPE` dims), online spherical topic codebook, incremental `O(N · D)` merge-cost caching, and log-mass attention bias (`α · ln(M)`).
- **Orbital memory:** Statement segmentation with preceding context spans, NLL surprisal gating, automatic update/supersede chain linking, IDF/BM25 + multi-hop entity/variable graph recall, and Space-Saving frequency sketch.
- **ROCm ISA & parity (`gfx1201`):** 6 kernels (`nm_inv_rope_bridge`, `nm_pairwise_merge_cost_rows`, `nm_reduce_row_best`, `nm_merge_pair_in_place`, `nm_merge_pair_indirect`, `nm_materialize_frame_rope`), `2,466` instructions, `0` register spills, `0` scratch; GPU parity max abs error `1.79e-7` (`inv_rope`) and `1.19e-7` (`materialize_frame`).

## References and Attribution

`narmer` is an independent clean-room implementation written from scratch in Rust, C99, HIP, and CUDA, drawing on published fixed-budget KV merging, pre-RoPE remapping, episodic memory, and KV rehydration literature:

- W. Cui & M. Xu, *AsymKV: Homogeneous Keys, Heterogeneous Values* (NeurIPS 2025); L. Liu et al., *KVSlimmer* (2026).
- X. Liu et al., *ReAttention: Training-Free Infinite Context with Finite Attention Scope* (ICLR 2025).
- Z. Fountas et al., *EM-LLM: Human-inspired Episodic Memory for Infinite Context LLMs* (ICLR 2025).
- J. Yao et al., *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion* (2024).
- D. Bolya et al., *Token Merging: Your ViT but Faster* (ICLR 2023).
- Curtis Siemens, *Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models*, arXiv:2612.17084 (2026).

`narmer` is not affiliated with, sponsored by, or endorsed by any of the authors, organizations, hardware vendors, or model providers referenced above. All product names and trademarks are the property of their respective owners. Provided under the MIT License without warranty of any kind, including non-infringement.

## License

MIT License — Copyright (c) 2026 Signalistics.
