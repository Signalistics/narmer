<p align="center">
  <img src="assets/narmer-logo-transparent.png" alt="narmer logo" width="140" />
</p>

<h1 align="center">narmer</h1>

<p align="center">
  Fixed-memory long-context KV cache library for unmodified LLMs.<br/>
  Zero-dependency Rust · C99 ABI · ROCm/HIP &amp; CUDA (Linux &amp; Windows) kernels.
</p>

---

Standard LLM KV caches grow linearly with conversation length until decode slows down or VRAM runs out. `narmer` keeps global-attention KV caches at a fixed size (for example, `2,048`–`4,096` tokens) past **4,000,000 tokens** on a single GPU — with no retraining or weight changes.

## How It Works

- **Fixed-size KV cache:** Keeps the system prompt and recent tokens exact while merging older tokens into compact slots inside a fixed buffer. Sliding-window and linear/recurrent layers stay untouched in native `O(1)` state.
- **Exact text memory:** Saves high-signal facts, numbers, code, and updates in a compact RAM + disk-paged orbital store so exact details survive compression.
- **On-demand recall (Lexical or Hybrid RRF):** On each user turn, relevant records are selected via BM25 + entity/supersede graph expansion — optionally fused with dense semantic embeddings via single- or multi-query Reciprocal Rank Fusion — re-prefilled with the already-loaded model weights, and injected into the recall band of the fixed KV cache.

## Core & Kernel Performance

Measured on Qwen4 global-attention geometry (`10` global layers × `2` KV heads × `256` head dim, `gist_cap = 384`, `bridge_cap = 96`) with `O(N)` bilinear Gram updates and fused persistent-workgroup GPU compaction:

| Operation | Hardware | Latency / Throughput |
| --- | --- | ---: |
| `narmer-core` parallel ingest (`AVX-512F` + `O(N)` Gram) | x86-64 CPU (Ryzen 9 9900X3D) | **44,000–46,800 tok/s** |
| `narmer-core` parallel ingest (`NEON` + `O(N)` Gram) | ARM64 Cortex-X925 | **34,342 tok/s** |
| `narmer-core` 20-head interleaved materialize (reusable buffers, `AVX-512F` RoPE) | x86-64 CPU (Ryzen 9 9900X3D) | **0.43 ms** (`0.31 ms` best) |
| `narmer-core` 10K × 1024d dense recall (1-query / 5-query RRF, `AVX-512F` slab) | x86-64 CPU (Ryzen 9 9900X3D) | **0.29 ms** / **1.24 ms** |
| `narmer-gpu` zero-copy GPU-to-GPU cycle (`HipZeroCopyField`, BF16/FP16/FP32, 0 PCIe K/V) | AMD Radeon AI PRO R9700 (`gfx1201`) | **560–583 µs** compact / **746–760 µs** full cycle (**128.7K tok/s**, `0` spills) |
| `narmer-gpu` zero-copy GPU-to-GPU cycle (`CudaZeroCopyField`, BF16/FP16/FP32, 0 PCIe K/V) | NVIDIA GB10 (`sm_121`, Linux) | **777–813 µs** compact / **1.01–1.11 ms** full cycle (**94.9K tok/s**) |
| `narmer-gpu` fused batched 20-head compaction (CUDA) | NVIDIA GeForce RTX 5070 Ti (`sm_120`, Windows 11) | **669 µs** (`725 µs` full 3-stage async pipeline) |

`narmer-gpu` also provides **batched multi-head kernels** (`grid = num_heads`, 1 workgroup per head) and **async `*_on_stream` 3-stage pipelines** (`inv_rope_batched` → `merge_to_budget_batched` → `materialize_batched`) for both ROCm/HIP (`gfx1151`, `gfx1201`) and CUDA (Linux `sm_121` and Windows 11 MSVC `sm_120`).

## End-to-End LLM Benchmarks

### AMD Radeon AI PRO R9700 (32 GiB) — Unmodified `Swift-Qwen4-35B-A3B` + DFlash2 (Hipfire)

12-task long-context suite (6 recall/multi-hop/supersession tasks + 6 multi-step reasoning tasks covering scattered arithmetic, 4-step inventory state tracking, scattered Python code tracing, lookalike resistance, SLA comparison, and post-context math):

| Context | Mode | KV Cache Size | VRAM | End-to-End Wall | Recall Latency | Decode Speed | Score |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 64K | Full KV (FP8 + DFlash2) | 1,285 MB | 26.73 GiB | 27.7 s | — | 239.6 tok/s | 12 / 12 |
| 64K | **narmer (`2,048` ctx + DFlash2)** | **20.3 MB (63.2× smaller)** | **24.29 GiB** | **19.5 s** | **58.2 ms** | **282.2 tok/s** | **12 / 12** |
| 256K | **narmer (`2,048` ctx + DFlash2)** | **19.2 MB (260.7× smaller)** | **24.30 GiB** | **57.2 s** | **58.1 ms** | **290.2 tok/s** | **12 / 12** |
| **1M** | Full KV (FP8 + DFlash2) | ~20.0 GB | **OOM** | — | — | — | — |
| **1M** | **narmer (`2,048` ctx + DFlash2)** | **20.2 MB (991.8× smaller)** | **24.29 GiB** | **210.1 s (4,871 tok/s)** | **57.9 ms** | **277.1 tok/s** | **12 / 12** |

### Zero-Keyword & Real-World Document Benchmarks (R9700, Hybrid `Qwen3-Embedding-0.6B-Q` + BM25)

Evaluated end-to-end with unmodified `Swift-Qwen4-35B-A3B` + DFlash2 (`Qwen/Qwen3-Embedding-0.6B-Q` on CPU, `0` VRAM):

- **NoLiMa `16K` (all 68 official cases, standard + hard, 1-hop + 2-hop):** **`62/68` (`91.2%`)** live end-to-end (`100%` retrieval Recall@12, `127.9 ms` avg recall, `231.0 tok/s` decode, `25.18 GiB` VRAM).
- **NoLiMa `64K` (all 68 official cases, standard + hard, 1-hop + 2-hop):** **`58/68` (`85.3%`)** live end-to-end (`95.6%` retrieval Recall@12, `131.6 ms` avg recall, `239.6 tok/s` decode, **`25.18 GiB` VRAM** — `0.00 GiB` growth from `16K` to `64K`).
- **LongBench v2 (`<=64K`, 24-item 6-domain stratified slice, `max_new = 2048`):** Full-KV + DFlash2 (`73,728` ctx) scored **`14/23` (`60.9%`)** at `238.9 tok/s` (`26.65 GiB`, 1 item skipped at `88.6K` tokens); Hybrid `narmer` with the zero-dep structured auto-profiler (`10,240` physical ctx, `3,584` recalled cap) scored **`14/24` (`14/23 = 60.9%` on the same 23 items)** at **`266.7 tok/s`** (`26.22 GiB`), outperforming Full-KV on **Code Repository Understanding (`5/5` vs `4/5`)** and **Single-Document QA (`3/4` vs `2/4`)**.

### NVIDIA GB10 (`sm_121`, CUDA) & AMD R9700 (`gfx1201`, ROCm) — Tessera `Swift-Qwen4-35B-A3B`

6-task `narmer-eval` suite (`frame_ctx = 4,096`, `BF16` KV, flat memory):

| Hardware & Backend | Context | KV Compression | VRAM | End-to-End Wall | Effective Ingest | Recall Latency | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| AMD R9700 (ROCm) | 64K | 75.3× | 20.18 GiB | 24.7 s | 2,577 tok/s | 75.9 ms | **6 / 6** |
| AMD R9700 (ROCm) | 256K | 306.4× | 20.18 GiB | 88.6 s | 2,873 tok/s | 74.7 ms | **6 / 6** |
| NVIDIA GB10 (CUDA) | 64K | 76.5× | 17.92 GiB | 20.9 s | 3,040 tok/s | 96.6 ms | **6 / 6** |
| NVIDIA GB10 (CUDA) | 256K | 301.8× | 17.92 GiB | 77.8 s | 3,273 tok/s | 98.0 ms | **6 / 6** |
| NVIDIA GB10 (CUDA) | **1M** | **1,218.9×** | **17.92 GiB** | **300.4 s** | **3,399 tok/s** | **98.3 ms** | **6 / 6** |
| NVIDIA GB10 (CUDA) | **4M** | **4,922.9×** | **17.92 GiB** | 4,049.5 s* | 1,010 tok/s* | 152.4 ms* | **6 / 6** |

*\*4M sweep measured prior to the v0.2.0 ingestion and I/O optimizations.*

### NVIDIA GeForce RTX 5070 Ti (`sm_120`, 16 GiB, Windows 11 CUDA 13.5) — Tessera `Gemma-4-E4B` (`ProportionalHalf` RoPE + `CudaFieldCompactor`)

6-task `narmer-eval` suite (`BF16` KV, `4` global `512d` layers + `35` sliding-window layers, fused GPU compaction):

| Context | Mode | KV Cache Size | VRAM | End-to-End Wall | Effective Ingest | Recall Latency | Decode Speed | Score |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 8K | Full-KV Baseline (`12,288` ctx) | 128.3 MB (1.0×) | 3.25 GiB | 4.7 s | 1,747 tok/s | — | 67.9 tok/s | **6 / 6** |
| 8K | Streaming Baseline (`2,048` ctx) | 5.4 MB (23.9×) | 3.19 GiB | 3.5 s | 2,341 tok/s | — | 105.5 tok/s | 0 / 6 |
| 8K | **narmer (`2,048` frame)** | **13.0 MB (9.9× smaller)** | **3.19 GiB** | **4.2 s** | **1,959 tok/s** | **52.8 ms** | **120.2 tok/s (+77%)** | **6 / 6** |
| 64K | **narmer (`4,096` frame, CUDA compact)** | **12.4 MB (80.2× smaller)** | **3.29 GiB** | **19.4 s** | **3,277 tok/s** | **52.1 ms** | **116.7 tok/s** | **6 / 6** |
| 256K | **narmer (`4,096` frame)** | **13.0 MB (306.9× smaller)** | **3.29 GiB** | **70.4 s** | **3,616 tok/s** | **53.7 ms** | **118.5 tok/s** | **6 / 6** |
| **1M** | Full-KV Baseline | ~15.95 GB | **OOM (16 GiB GPU)** | — | — | — | — | — |
| **1M** | **narmer (`4,096` frame, CUDA compact)** | **12.4 MB (1,288.7× smaller)** | **3.29 GiB** | **286.7 s** | **3,562 tok/s** | **52.1 ms** | **117.9 tok/s** | **6 / 6** |

## Quickstart

`crates/narmer-gpu/build.rs` auto-detects the local ROCm (`amdgpu-arch` / `rocminfo`) or CUDA (`nvidia-smi`) GPU architecture automatically when `NARMER_HIP_ARCH` / `NARMER_CUDA_ARCH` is unset.

```bash
# Pure Rust tests (zero external dependencies)
cargo test --workspace

# ROCm/HIP kernel build and GPU parity test (auto-detects gfx1151/gfx1201; override via NARMER_HIP_ARCH)
cargo test -p narmer-gpu --features rocm

# CUDA kernel build and GPU parity test (Linux & Windows MSVC; auto-detects sm_120/sm_121; override via NARMER_CUDA_ARCH)
cargo test -p narmer-gpu --features cuda

# Build C99 static/shared library for C, C++, or Zig engines
cargo build --release -p narmer-ffi

# Synthetic long-context CPU benchmark
cargo run --release -p narmer-cli -- --tokens 32768
```

On Windows with MSVC, run CUDA builds from a Visual Studio Developer shell (with `%CUDA_PATH%\bin` on `PATH`).

See [docs/INTEGRATION.md](docs/INTEGRATION.md) for the step-by-step recipe to wire `narmer` into an inference engine (Rust, Zig, C, or C++).

## Technical Details

### Workspace Layout

- `crates/narmer-core`: Zero-dependency Rust core (Tier 1 fixed-frame KV manager with `O(N)` bilinear Gram updates + Tier 2 disk-paged orbital memory, planar parallel batch absorption, runtime AVX-512F/AVX2+FMA/NEON SIMD, optional single- and multi-query hybrid RRF recall).
- `crates/narmer-gpu` & `kernels/`: ROCm/HIP (`gfx11`/`gfx1151`/`gfx12`) and CUDA (`sm_80`–`sm_121`, Linux & Windows MSVC) fused persistent-workgroup and batched multi-head GPU kernels with async `*_on_stream` wrappers and native `--features rocm` / `--features cuda` bindings.
- `crates/narmer-ffi` & `include/narmer.h`: C99 ABI (`libnarmer_ffi.a` / `libnarmer_ffi.so`) verified with `-std=c99 -Wall -Wextra -Werror`.
- `crates/narmer-cli`: Synthetic long-context verifier and throughput benchmark (`narmer-bench`).
- `docs/INTEGRATION.md`: Engine integration contract and production recipe.

### Architecture & Kernel Verification

- **Fixed KV frame layout:** `[anchor][gist][recalled][bridge][window]` per global attention layer, supporting `RotateHalf`, `Interleaved`, and Gemma 4 `ProportionalHalf` RoPE (including partial rotary / `NOPE` dims), online spherical topic codebook, `O(N)` bilinear Gram + incremental row-minimum merge caching, L1-resident SoA well metadata, bounded log-mass attention bias (`min(α · ln(M), mass_bias_max)`), optional BF16 NVMe gist spill (`NMG2`), and full cold session checkpoints (`NMS1`).
- **Orbital memory:** Statement segmentation with preceding context spans, `RecordRole` (`User`/`Assistant`/`Tool`/`Document`) attribution, cross-turn follow-up enrichment, NLL surprisal gating, automatic update/supersede chain linking, bounded disk-budget eviction, flat contiguous embedding slab with 4-row SIMD scoring, IDF/BM25 + optional multi-query dense RRF + multi-hop entity/variable graph recall, per-record rehydrated KV LRU cache, and Space-Saving frequency sketch.
- **GPU ISA & parity:** Unified `GpuBackend` and backend-agnostic `AnyZeroCopyField` / `ZeroCopyField` adaptor (wrapping `HipZeroCopyField`/`CudaZeroCopyField` over raw `KvCacheView` device pointers in `FP32`/`BF16`/`FP16`, plus `HipFieldCompactor`/`CudaFieldCompactor` and `HipDenseScorer`/`CudaDenseScorer`), fused persistent-workgroup bilinear-Gram compaction, batched multi-head dispatch, and async `*_on_stream` pipelines verified across:
  - **AMD R9700 (`gfx1201`, ROCm):** 9/9 parity tests (`<=2.38e-7` F32 error, IEEE-754 RNE BF16/FP16 parity across interleaved & head-major layouts, Gemma 4 `ProportionalHalf`, `HipDenseScorer`, `HipFieldCompactor`, and `HipZeroCopyField`), `23` kernels, `0` VGPR spills, `0` scratch.
  - **AMD Strix Halo (`gfx1151`, ROCm):** Fused persistent-workgroup + 20-WGP batched dispatch verified.
  - **NVIDIA GB10 (`sm_121`, Linux CUDA) & RTX 5070 Ti (`sm_120`, Windows 11 CUDA 13.5):** 9/9 parity tests pass on GB10 (`<=2.38e-7` F32 error, bit-identical IEEE-754 RNE BF16/FP16 zero-copy parity with R9700, Gemma 4 `ProportionalHalf` `8 × 512d`, unaligned `head_dim`, async `*_on_stream` batched pipeline, `CudaDenseScorer`, `CudaFieldCompactor`, and `CudaZeroCopyField`).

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
