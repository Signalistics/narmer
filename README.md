<p align="center">
  <img src="assets/narmer-logo-transparent.png" alt="narmer logo" width="140" />
</p>

<h1 align="center">narmer</h1>

<p align="center">
  Fixed-memory long-context KV cache library for unmodified LLMs.<br/>
  Zero-dependency Rust · C99 ABI · ROCm/HIP &amp; CUDA kernels.
</p>

---

Standard LLM KV caches grow linearly with conversation length until decode slows down or VRAM runs out. `narmer` keeps global-attention KV caches at a fixed size (for example, `1,792` tokens) all the way past **2,000,000 tokens** on a single 32 GiB GPU — with no retraining or weight changes.

## How It Works

- **Fixed-size KV cache:** Keeps your system prompt and recent tokens exact, while merging older tokens into compact slots inside a fixed buffer. Sliding-window and linear/recurrent layers stay untouched.
- **Exact text memory:** Saves high-signal facts, numbers, code, and updates in a tiny RAM + disk store so exact details survive compression.
- **On-demand recall:** On each user turn, relevant records are re-prefilled using the already-loaded model weights and injected into a small recall band inside the KV cache — without altering the visible prompt.

## Benchmarks (`AMD Radeon AI PRO R9700`, 32 GiB)

Head-to-head on unmodified `Swift-Qwen4-35B-A3B` (Hipfire, 12-task suite: 6 recall/multi-hop/update tasks + 6 long-context reasoning tasks covering scattered arithmetic, 4-step state tracking, scattered Python code tracing, adversarial lookalikes, SLA comparison, and post-context math):

| Context | Mode | KV Cache Size | VRAM | Decode Speed | Score |
| ---: | --- | ---: | ---: | ---: | :---: |
| 4K | Full KV (FP8 baseline) | 118.1 MB | 25.03 GiB | 101.4 tok/s | 12 / 12 |
| 4K | **narmer (`1,792` slots)** | **20.7 MB (5.3× smaller)** | **23.54 GiB** | **102.3 tok/s** | **12 / 12** |
| 64K | Full KV (FP8 baseline) | 1,278.1 MB | 26.04 GiB | 99.7 tok/s | 12 / 12 |
| 64K | **narmer (`1,792` slots)** | **19.5 MB (65.9× smaller)** | **23.54 GiB** | **103.1 tok/s (+3.4%)** | **12 / 12** |
| 256K | Full KV (FP8 baseline) | 5,012.2 MB | 29.31 GiB | 79.7 tok/s | 12 / 12 |
| 256K | **narmer (`1,792` slots)** | **19.4 MB (258.2× smaller)** | **23.54 GiB** | **103.0 tok/s (+29.2%)** | 11 / 12* |
| 512K | Full KV (FP8 baseline) | 9,991.7 MB | 31.70 GiB | 60.9 tok/s | 12 / 12 |
| 512K | **narmer (`1,792` slots)** | **19.3 MB (517.7× smaller)** | **23.54 GiB** | **103.6 tok/s (+70.1%)** | **12 / 12** |
| **1M** | Full KV (FP8 baseline) | ~20.0 GB | **OOM** | — | — |
| **1M** | **narmer (`1,792` slots)** | **19.5 MB (1,025× smaller)** | **23.54 GiB** | **102.8 tok/s** | **12 / 12** |
| **2M** | Full KV (FP8 baseline) | ~40.0 GB | **OOM** | — | — |
| **2M** | **narmer (`1,792` slots)** | **19.4 MB (2,057× smaller)** | **23.54 GiB** | **103.3 tok/s** | 11 / 12* |

*\*At `256K` and `2M`, every required fact was recalled; one verbose reasoning answer hit the 256-token output cap mid-explanation. Average recall latency stayed at `78–100 ms` across all lengths. Ablations at `4K`: streaming-only scored `2/12`, Tier 1 field-only scored `3/12`.*

Also verified on Tessera with `Swift-Qwen4-35B-A3B` (`42/42` from `4K` to `1M`, `1,272×` smaller KV) and `Qwen3.8-27B` (`24/24` from `4K` to `64K`, `78.2×` smaller KV at flat `9.58 GiB` VRAM).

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

See [docs/INTEGRATION.md](docs/INTEGRATION.md) for the step-by-step recipe to wire `narmer` into an inference engine (Rust, Zig, C, or C++).

## Technical Details

### Workspace Layout

- `crates/narmer-core`: Zero-dependency Rust core (Tier 1 fixed-frame KV manager + Tier 2 disk-paged orbital memory, multi-head parallel batch absorption).
- `crates/narmer-gpu` & `kernels/`: ROCm/HIP (`gfx11`/`gfx12`) and CUDA (`sm_80`–`sm_121`) GPU kernels and optional native HIP bindings (`--features rocm`).
- `crates/narmer-ffi` & `include/narmer.h`: C99 ABI (`libnarmer_ffi.a` / `libnarmer_ffi.so`) verified with `-std=c99 -Wall -Wextra -Werror`.
- `crates/narmer-cli`: Synthetic long-context verifier and throughput benchmark (`narmer-bench`).
- `docs/INTEGRATION.md`: Engine integration contract and production recipe.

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
