<p align="center">
  <img src="assets/narmer-logo-transparent.png" alt="narmer logo" width="140" />
</p>

<h1 align="center">narmer</h1>

<p align="center">
  Fixed-memory long-context KV cache and orbital recall library for unmodified LLMs.<br/>
  Zero-dependency Rust · C99 ABI · Zero-Copy ROCm/HIP &amp; CUDA (Linux &amp; Windows) kernels.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-red.svg" alt="License: MITNC-1.0" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-0.7.0-blue.svg" alt="Version 0.7.0" /></a>
</p>

---

Standard LLM KV caches grow linearly with conversation or document length until decode slows down or VRAM runs out. `narmer` bounds global-attention KV caches to a fixed physical frame (e.g., `2,048`–`10,240` tokens, `~20–31 MiB` per slot) past **4,500,000 tokens** on a single GPU — with no retraining, no learned indexer, no weight modifications, and **zero KV tensor bytes crossing PCIe** on the GPU zero-copy path.

```text
|<-- anchor -->|<--- gist (Tier 1) --->|<-- recalled (Tier 2) -->|<-- bridge -->|<-- window -->| Q |
   exact sys     merged KV wells (VRAM)   ephemeral turn recall     staging      exact recent
```

## How It Works

- **Tier 1 (Zero-Copy Fixed KV Field):** Keeps the system prompt (`anchor`) and recent tokens (`window`) exact while merging older global-attention KV tokens into mass-weighted pre-RoPE wells inside a fixed VRAM buffer (`HipZeroCopyField` / `CudaZeroCopyField`). Sliding-window and linear/recurrent layers (e.g., Gated DeltaNet) stay untouched in native `O(1)` state.
- **Tier 2 (Structure-Aware Orbital Memory):** Saves verbatim text/token records (facts, code files, diffs, CSV/TSV/JSON/JSONL tables, multi-session chat logs, and overflowing XML/Gemini/MCP `<tools>` schemas) in compact RAM + optional NVMe storage.
- **On-Demand Recall & Rehydration:** On each turn, hybrid BM25 + optional dense semantic RRF + entity/supersession graph + incremental MMR selects relevant passages, sends only **~8–16 KB of token IDs** across PCIe, and rehydrates them into the `recalled` band of the fixed KV frame.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design, how `narmer` compares to sparse attention and KV paging, and how it behaves over PCIe, Tensor Parallelism, and Expert Parallelism.

## Headline Results (`v0.6.0` – `v0.7.0`)

![Narmer v0.7.0 Full 503/503 LongBench v2 and Confidence-Gated Dense-Only HyDE NoLiMa 64K](assets/bench-v070-overview.svg)

End-to-end benchmarks with unmodified base `Qwen4-35B-A3B` (`EXLR8 K4`, `10,240` fixed frame, `31.2 MiB` global KV, `0` skipped items) and dense `Qwen3.8-27B` (`EXLR8 2.35 bpw`, `10.78 GiB` VRAM) across AMD R9700 (`gfx1201`), NVIDIA GB10 (`sm_121`), and NVIDIA RTX PRO 6000 Blackwell (`sm_120`):

| Benchmark | Unmodified Full-KV Parent | **`narmer` (`v0.6.0`–`v0.7.0`)** | Delta / Parity | VRAM (`narmer`) |
| --- | :---: | :---: | :---: | ---: |
| **LongBench v2 Full `503/503`** (`135.1M` tokens, up to `4.52M`, `v0.7.0`) | *OOM / hard cap past `262K`* | **`58.8%` (`296/503`, `0` skip)** | **`+2.4 pp` (`+12`)** vs `v0.6.0` (`284/503`), `0` band regressions; **`>1M` `66.7%`** | `20.19 GiB` |
| **LongBench v2 `dev96` (`<=512K`, base `Qwen4-35B-A3B`)** | *OOM / hard cap past `262K`* | **`65.6%` (`63/96`, `0` skip)** | **`+12.5 pp` (`+23.5%` rel)** vs `v0.6.0` (`53.1%`); `128–512K` `75.0%` | `20.19 GiB` |
| **LongBench v2 `dev96` (`<=512K`, dense `Qwen3.8-27B`)** | *OOM / hard cap past `262K`* | **`55.2%` (`53/96`, `0` skip)** | `Code 87.5%`, `Struct 80.0%`, `128–256K 70.0%` on half VRAM | `10.78 GiB` |
| **LongBench v2 `64K–128K`** (matched `48`-item slice, `v0.6.0`) | `54.2%` (`26/48`, `27.01 GiB` RTX PRO 6000) | **`60.4%` (`29/48`, `0` skip)** | **`+6.2 pp` ahead of Full-KV** (`+8.3 pp` vs `v0.5.1`) | `20.45 GiB` |
| **NoLiMa `64K`** (`68` cases, confidence-gated dense-only HyDE, `v0.7.0`) | `26.5%` (`18/68`, attention diluted) | **`72.1%` (`49/68`)** / `73.5%` (`50/68` uncond.) | **`+10.3 pp` (`+7/-0`)** vs `v0.6.3` (`2.72×` Full-KV); `0/64` LB regressions | `20.18 GiB` |
| **1M Context (`12`-task suite, Hipfire + DFlash2)** | *OOM (`~20 GB` KV alone)* | **`12/12` (`277.1 tok/s`, `57.9 ms` recall)** | `991.8×` KV compression (`20.2 MB` KV) | `24.29 GiB` |
| **Zero-Copy GPU Compaction (`narmer-gpu`, `0` PCIe K/V)** | — | **`560 µs`** compact / **`746 µs`** cycle (R9700) | **`128.7K tok/s`**, `0` VGPR spills; `9/9` ROCm & CUDA parity | Fixed |

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the complete version-by-version ledger (`v0.1.0` → `v0.7.0`), full `503/503` LongBench v2 tables, held-out `407`-item generalization audit, confidence-gated Dense-Only HyDE results, cross-model charts, NVIDIA RTX PRO 6000 Blackwell (`139 tok/s`, `8×` multi-slot DFlash2), RTX 5070 Ti `Gemma-4-E4B` (`1M` in `3.29 GiB`), and core/GPU microbenchmarks.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Tier-1 KV field, Tier-2 orbital memory, comparison with sparse attention & KV paging, PCIe & TP/EP behavior, `NMS1`/`NMG2` formats |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Full `v0.1.0` → `v0.7.0` release progression, `503/503` LongBench v2 tables, confidence-gated HyDE `NoLiMa`, cross-model charts, Full-KV parity, multi-GPU & kernel microbenchmarks |
| [docs/INTEGRATION.md](docs/INTEGRATION.md) | Four-hook engine integration contract for Rust, C, C++, and Zig (`AnyZeroCopyField`, `include/narmer.h`, 1-line `attn_bias` hook) |
| [docs/CONFIGURATION.md](docs/CONFIGURATION.md) | Complete `NarmerConfig` reference, `OperatingMode` guide, and starting recipes by GPU and workload |
| [CHANGELOG.md](CHANGELOG.md) | Full release history (`v0.1.0` → `v0.7.0`) with behavioral changes and measured benchmark deltas |

## Quickstart

`crates/narmer-gpu/build.rs` auto-detects the local ROCm (`amdgpu-arch` / `rocminfo`) or CUDA (`nvidia-smi`) GPU architecture when `NARMER_HIP_ARCH` / `NARMER_CUDA_ARCH` is unset.

```bash
# Pure Rust unit, integration, and C99 FFI smoke tests (zero external dependencies)
cargo test --workspace --release

# ROCm/HIP kernel build and zero-copy GPU parity test (auto-detects gfx1151/gfx1201)
cargo test -p narmer-gpu --features rocm --release

# CUDA kernel build and zero-copy GPU parity test (Linux & Windows MSVC; auto-detects sm_120/sm_121)
cargo test -p narmer-gpu --features cuda --release

# Build C99 static/shared library for C, C++, or Zig engines
cargo build --release -p narmer-ffi

# Synthetic long-context CPU throughput benchmark
cargo run --release -p narmer-cli -- --tokens 32768
```

On Windows with MSVC, run CUDA builds from a Visual Studio Developer shell with `%CUDA_PATH%\bin` on `PATH`.

## Workspace Layout

- `crates/narmer-core`: Zero-dependency Rust core (Tier-1 fixed-frame KV field with `O(N)` bilinear Gram updates, Tier-2 orbital memory & structure-aware chunkers/profilers, runtime `AVX-512F`/`AVX2+FMA`/`NEON` SIMD, `NMS1` checkpoints, `NMG2` BF16 spill).
- `crates/narmer-gpu` & `kernels/`: Zero-copy ROCm/HIP (`gfx11`/`gfx1151`/`gfx12`) and CUDA (`sm_80`–`sm_121`, Linux & Windows MSVC) fused persistent-workgroup and batched multi-head GPU kernels with native `--features rocm` / `--features cuda` bindings.
- `crates/narmer-ffi` & `include/narmer.h`: Panic-safe C99 ABI (`libnarmer_ffi.a` / `libnarmer_ffi.so`) verified with `-std=c99 -Wall -Wextra -Werror`.
- `crates/narmer-cli`: Synthetic long-context verifier and throughput benchmark (`narmer-bench`).

## Why Narmer?

<img src="assets/narmer-palette.jpg" alt="Both sides of the Narmer Palette" width="260" align="right" />

Narmer was a king of ancient Egypt around the 31st century BC. In the late 1800s, the [Narmer Palette](https://en.wikipedia.org/wiki/Narmer_Palette) was discovered in the Temple of Horus at Nekhen, engraved with some of the earliest hieroglyphics known. The Narmer Palette speaks to us across millennia, encoding knowledge of the deep history of Egypt, though we can only theorize about its origin and original purpose. As we look at the ancient past encapsulated in this relic, so too do we find new ways to encode and retrieve our data in the modern day.

<br clear="right" />

## References and Attribution

`narmer` is an independent clean-room implementation written from scratch in Rust, C99, HIP, and CUDA, drawing on published fixed-budget KV merging, pre-RoPE remapping, episodic memory, and KV rehydration literature:

- W. Cui & M. Xu, *AsymKV: Homogeneous Keys, Heterogeneous Values* (NeurIPS 2025); L. Liu et al., *KVSlimmer* (2026).
- X. Liu et al., *ReAttention: Training-Free Infinite Context with Finite Attention Scope* (ICLR 2025).
- Z. Fountas et al., *EM-LLM: Human-inspired Episodic Memory for Infinite Context LLMs* (ICLR 2025).
- J. Yao et al., *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion* (2024).
- D. Bolya et al., *Token Merging: Your ViT but Faster* (ICLR 2023).
- Curtis Siemens, *Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models*, arXiv:2612.17084 (2026).

`narmer` is not affiliated with, sponsored by, or endorsed by any of the authors, organizations, hardware vendors, or model providers referenced above. All product names and trademarks are the property of their respective owners. Provided without warranty of any kind, including non-infringement.

## License

Licensed under the **MIT + NO CLAUDE License (`MITNC-1.0` / `SPDX-License-Identifier: LicenseRef-MITNC-1.0`)** — permissive source-available terms for everyone except Anthropic, PBC. See [LICENSE](LICENSE) for full terms.

Copyright (c) 2026 Signalistics.
