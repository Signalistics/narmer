# Narmer Benchmarks

Comprehensive benchmark ledger across `narmer` releases (`v0.1.0` through `v0.7.0`), covering full `503/503` LongBench v2 qualification (`v0.5.1 → v0.7.0`), held-out generalization verification (`407` unseen items vs `dev96`), confidence-gated dense-only HyDE on implicit long-context reasoning (`NoLiMa 64K`), cross-model MoE + dense verification (`Qwen4-35B-A3B` and `Qwen3.8-27B`), head-to-head Full-KV parent parity, multi-GPU hardware verification (AMD ROCm/HIP and NVIDIA CUDA Blackwell), speculative multi-slot scaling, and core/GPU kernel microbenchmarks.

---

## Methodology & Evaluation Controls

Unless noted otherwise, real-world long-context benchmarks use:
- **Primary model:** Unmodified `Swift-Qwen4-35B-A3B` (`EXLR8 K4`, `10` global GQA layers × `2` KV heads × `256` head dim + `30` Gated DeltaNet recurrent layers, `BF16` KV cache, QSA dense-frame override, greedy decoding, `--thinking`, `--max-new-tokens 2048`).
- **Cross-model verification (`v0.6.0`–`v0.6.3`):** Unmodified base `Qwen4-35B-A3B-exlr8-k4` (`kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4`, `--manifest k4`, `BF16` PLE) on AMD R9700 & NVIDIA RTX PRO 6000 Blackwell (`sm_120`), plus unmodified dense `Qwen3.8-27B` (`qwen3.8-27b-exlr8-bit235`, `16` global causal layers × `4` KV heads × `256` head dim + `192` recurrent ops, `BF16` KV) on AMD R9700.
- **Fixed `narmer` frame:** `frame_ctx = 10,240`, `gist_cap = 512`, `recalled_cap = 3,584`, `bridge_cap = 96`, `window_cap = 512` (`~31.2 MiB` global KV per slot, fixed from `8K` to `4.52M` tokens).
- **Tier-2 hybrid retrieval:** `Qwen/Qwen3-Embedding-0.6B` (1024-d L2-normalized) + `narmer-core` Okapi BM25 + entity/supersession graph + document-centered incremental MMR (`recall_max_records = 14`, `1,200`-char chunks / `240`-char overlap).
- **Modes:** `StreamingAndOrbital` on `<= 64K`; `FieldAndOrbital` (Tier-1 zero-copy GPU gist + Tier-2 orbital recall) on all `> 64K` bands through `4.52M` tokens.
- **Hardware:**
  - AMD Radeon AI PRO R9700 (`32 GiB`, ROCm `gfx1201`)
  - NVIDIA RTX PRO 6000 Blackwell Server Edition (`96 GiB`, CUDA `sm_120`, CUDA 12.8)
  - NVIDIA GB10 (`121.7 GiB` unified, CUDA `sm_121`)
  - NVIDIA GeForce RTX 5070 Ti (`16 GiB`, Windows 11 CUDA `sm_120`, CUDA 13.5)
  - AMD Ryzen 9 9900X3D (x86-64 `AVX-512F`) & ARM64 Cortex-X925 (`NEON`)

---

## Release Progression (`v0.1.0` → `v0.7.0`)

| Version | Date | Key Milestones | Measured Highlights |
| --- | --- | --- | --- |
| **`v0.1.0`** | 2026-12-13 | Initial zero-dep Rust Tier-1/Tier-2 core, 6 HIP/CUDA kernels, C99 FFI | `6/6` synthetic needle/multi-hop/supersede; `0` VGPR spills on `gfx1201`; `1,526 tok/s` CPU ingest |
| **`v0.2.0`** | 2026-12-14 | Hybrid RRF recall, `O(B·N)` row-min cache, AVX-512F/NEON SIMD, native CUDA + HIP/CUDA Graphs | CPU ingest **23.2× faster** (`35,363 tok/s` x86-64); 20-head GPU compact **27.7× faster** (`1,591 µs` R9700, `935 µs` GB10); `6/6` up to `4M` tokens on GB10 (`17.92 GiB`) |
| **`v0.3.0`** | 2026-12-14 | `O(N)` bilinear Gram CPU/GPU compaction, Gemma 4 `ProportionalHalf` RoPE, Windows MSVC CUDA | CPU ingest **`46,825 tok/s`** x86-64 / `34,342 tok/s` ARM64; fused GPU compact **`700 µs`** R9700 / **`580 µs`** GB10 |
| **`v0.3.1`** | 2026-12-14 | Okapi BM25, Stage-5 MMR, centroid hubness removal, `CudaFieldCompactor` | NoLiMa 64K Recall@12 **`73.5% → 95.6%`** (`65/68`, `85.3%` live Hipfire+DFlash2); `Gemma-4-E4B` `6/6` at `1M` on 16 GiB RTX 5070 Ti (`3.29 GiB`, `+77%` decode vs Full-KV) |
| **`v0.4.0`–`v0.4.1`** | 2026-12-15 | 100% zero-copy `HipZeroCopyField`/`CudaZeroCopyField` (`0` PCIe K/V), `NMG2` BF16 spill, `NMS1` checkpoints, `document.rs` profiler | Zero-copy GPU cycle **`560–583 µs`** compact / **`746 µs`** full cycle (**`128.7K tok/s`** R9700, `94.9K tok/s` GB10); AVX-512F dense recall **`0.29 ms`** (10K × 1024d) |
| **`v0.5.0`** | 2026-12-16 | `StreamingAndOrbital` mode, budget-gated MMR stopping, `sharpness_mass_ratio = 1e6` fix | NoLiMa 64K `FieldAndOrbital` jumped **`66.2% → 89.7%`** (`+23.5 pp`); Tier-1 gist became **`+10.4 pp`** (`64K–128K`) and **`+12.5 pp`** (`128K–256K`) over zero-gist |
| **`v0.5.1`** | 2026-12-17 | System/`<tools>` overflow store (`RecordRole::{System, ToolSchema}`), cold Turn-1 recall | Tool-schema overflow recall **`1/6 → 6/6` (`100%`)**; Full `503/503` LongBench v2 **`52.7%` raw (`265/503`) / `54.7%` profiler-patched (`275/503`)**, `0` skipped up to `4.52M` |
| **`v0.6.0`** | 2026-12-19 | Structure-aware chunking/profiling (CSV/JSON/JSONL/Markdown/chat/multi-file code), CJK/Unicode/PDF normalization, starved-entity & opaque-code recall lifts, XML/Gemini/MCP tool schemas, core/FFI safety hardening, `sm_120` Blackwell parity | Full `503/503` LongBench v2 **`56.5%` (`284/503`, `+3.8 pp` raw / `+1.8 pp` patched, zero domain regressions)**; `64K–128K` matched slice **`60.4%` (`29/48`, `+6.2 pp` over Full-KV)**; `256K–512K` **`58.3%` (`+10.4 pp`)**; `NoLiMa 64K` **`61.8%` (`2.33×` Full-KV)**; `9/9` CUDA `sm_120` parity + `139 tok/s` on RTX PRO 6000 |
| **`v0.6.1`** | 2026-12-20 | Zero-copy 4-bit K-Walsh topic hash in GPU ingest, `1.93×` faster zero-alloc CPU recall, dialogue answer-label resolution, trailing 2-letter table codes, inline `(1)/(2)/(3)` clause splitting | Stratified 4-band `dev96` (`<=512K`, unmodified base `Qwen4-35B-A3B`) **`59.4%` (`57/96`, `+6.25 pp` vs `v0.6.0`)**; CPU recall **`1.073 ms`** (`1.93×` faster); zero regressions across all 4 bands and 6 domains |
| **`v0.6.2`** | 2026-12-20 | Zero-copy 4-bit **Value-vector (`v`)** orthogonal Walsh hash in GPU ingest, rare stem concept & proper-noun lift, exact opaque-code `window_floor` overshoot fix, `NarmerConfig::validate()` active `gist_cap` + host `frame_ctx` guard | Stratified 4-band `dev96` **`62.5%` (`60/96`, `+9.38 pp` vs `v0.6.0`, `+3.13 pp` vs `v0.6.1`)**; `128K–256K` **`75.0%`**, `256K–512K` **`75.0%`** (`+16.7 pp`), `Structured Data` **`80.0%`**; `72/72` workspace tests + `9/9` ROCm parity |
| **`v0.6.3`** | 2026-12-20 | Gentler `0.38` MMR `min_gain` floor for slots `7–8` before `0.47` slot-9+ pruning, top-10 Rank-1 boundary continuity lift, zero-alloc PDF/HTML Unicode artifact sanitization on packed recalled text | Stratified 4-band `dev96` **`65.6%` (`63/96`, `+12.50 pp` / `+23.5%` rel vs `v0.6.0`)**; `<=64K` **`62.5%` (`+6.3 pp` vs `v0.6.2`)**, `64K–128K` **`59.4%`**, `128K–512K` **`75.0%`**; `NoLiMa 64K` **`61.8%`** (`Qwen4-35B-A3B`) / **`60.3%`** (`Qwen3.8-27B` @ `10.03 GiB`); dense `Qwen3.8-27B` `dev96` **`55.2%`** (`Code 87.5%`, `10.78 GiB`); `74/74` workspace + `9/9` ROCm parity |
| **`v0.7.0`** | 2026-12-21 | `RecallConfidence` / `assess_recall_confidence` (`narmer-core` + C99 FFI `nm_session_recall_confidence`) gating optional host-side dense-only HyDE (`oov >= 1`, `rare < 2`, `peak_dense_cos < 0.55`); full `503/503` LongBench v2 base-model qualification | Full `503/503` LongBench v2 **`58.85%` (`296/503`, `+2.39 pp` / `+12` vs `v0.6.0`, `0` band regressions, `>1M` `66.7%`)**; held-out `407` unseen items **`57.25%` (`+0.98 pp`)**; confidence-gated dense-only HyDE `NoLiMa 64K` **`72.1%` (`49/68`, `+7/-0`, `+10.3 pp`, `2.72×` Full-KV)** / unconditional **`73.5%` (`50/68`)** with **`0/64` LongBench regressions**; `75/75` workspace + `9/9` ROCm parity |

---

## `v0.7.0` Highlights: Full `503/503` LongBench v2 & Confidence-Gated Dense-Only HyDE

![Narmer v0.7.0 Full 503/503 LongBench v2 and NoLiMa 64K Confidence-Gated Dense-Only HyDE](../assets/bench-v070-overview.svg)

### Full `503/503` LongBench v2 (`v0.7.0` / `v0.6.3` Base `Qwen4-35B-A3B` vs `v0.6.0` `Swift-Qwen4`)

Evaluated fresh from a single binary across all **503 LongBench v2 items** (`135.05M` tokens, max `4,523,227` tokens, `0` skipped, flat `20.19 GiB` VRAM, `985.8 ms` avg rehydrate, `75.7 tok/s` R9700, `96/96` bit-exact determinism on `dev96`):

| Slice / Band | Items | `v0.6.0` (`Swift-Qwen4`) | **`v0.7.0` (Base `Qwen4-35B-A3B`)** | Delta | Avg Rehydrate |
| --- | ---: | :---: | :---: | :---: | ---: |
| **`<= 64K`** (`StreamingAndOrbital`) | 182 | `59.3%` (`108/182`) | **`59.9%` (`109/182`)** | `+0.5 pp` (`+1`) | `911.6 ms` |
| **`64K–128K`** (`FieldAndOrbital`) | 116 | `51.7%` (`60/116`) | **`52.6%` (`61/116`)** | `+0.9 pp` (`+1`) | `966.5 ms` |
| **`128K–256K`** (`FieldAndOrbital`) | 105 | `58.1%` (`61/105`) | **`61.0%` (`64/105`)** | **`+2.9 pp` (`+3`)** | `1,029.5 ms` |
| **`256K–512K`** (`FieldAndOrbital`) | 48 | `52.1%` (`25/48`) | **`64.6%` (`31/48`)** | **`+12.5 pp` (`+6`)** | `1,054.7 ms` |
| **`> 512K`** (to `4.52M`, `FieldAndOrbital`) | 52 | `57.7%` (`30/52`) | **`59.6%` (`31/52`)** | **`+1.9 pp` (`+1`)** | `1,137.2 ms` |
| **Ultra-long `> 1M` / `> 2M` / `> 3M`** | `33 / 14 / 8` | `60.6%` / `50.0%` / `62.5%` | **`66.7%` (`22/33`) / `57.1%` (`8/14`) / `62.5%` (`5/8`)** | **`+6.1` / `+7.1` / `±0.0 pp`** | — |
| **Held-out `407` unseen items (outside `dev96`)** | 407 | `56.27%` (`229/407`) | **`57.25%` (`233/407`)** | **`+0.98 pp` (`+4`)** | — |
| **Full `503/503` Total** | **503** | **`56.46%` (`284/503`)** | **`58.85%` (`296/503`)** | **`+2.39 pp` (`+12`)** | **`985.8 ms`** |

By domain (`v0.7.0` vs `v0.6.0` across all 503 items): **Long Structured Data** `69.7%` (`23/33`, `+12.1 pp`), **Code Repository** `68.0%` (`34/50`), **Long In-context Learning** `67.9%` (`55/81`, `+7.4 pp`), **Long Dialogue** `64.1%` (`25/39`), **Single-Document QA** `53.1%` (`93/175`, `+0.6 pp`), **Multi-Document QA** `52.8%` (`66/125`, `+2.4 pp`). Hard questions rose **`+3.5 pp`** (`169/311 → 180/311 = 57.9%`).

### Confidence-Gated Dense-Only HyDE (`NoLiMa 64K` & LongBench v2 Zero-Regression Gate)

Using `NarmerSession::recall_confidence` (`oov_stem_terms >= 1`, `rare_matched_stem_terms < 2`, `peak_dense_cos < 0.55`) to gate a domain-agnostic single-sentence hypothetical passage embedded into dense vector space only (`weight 0.85` alongside raw query `1.0`, zero BM25 keyword pollution):

| Benchmark (`Qwen4-35B-A3B`) | `v0.6.3` Baseline | Unconditional Dense HyDE | **`v0.7.0` Confidence-Gated Dense HyDE** | Delta (`v0.7.0` vs `v0.6.3`) |
| --- | :---: | :---: | :---: | :---: |
| **`NoLiMa 64K`** (`68` cases, implicit multi-hop) | `61.8%` (`42/68`) | `73.5%` (`50/68`, `+8`) | **`72.1%` (`49/68`, `fired=45/68`)** | **`+10.3 pp` (`+7 / -0`, `2.72×` Full-KV)** |
| **LongBench v2 `<= 64K`** (`64` items: `32` `dev96` + `32` unseen) | `57.8%` (`37/64`) | `53.1%` (`34/64`, `+3 / -6`) | **`57.8%` (`37/64`, `fired=14/64`)** | **`±0.0 pp` (`+0 / -0`, zero regressions)** |

---

## Stratified 4-Band LongBench v2 Progression (`v0.6.0` → `v0.6.3`)

Evaluated across a fixed 96-item stratified 4-band slice (`dev96`: `32 <=64K`, `32 64K–128K`, `20 128K–256K`, `12 256K–512K`, 20 sub-domains, `0` skipped) on unmodified base `Qwen4-35B-A3B-exlr8-k4` (`10K` fixed KV frame, `20.45 GiB` VRAM, `1.119 ms` CPU recall, `1,011.6 ms` avg rehydration, `75.3 tok/s`):

![Narmer v0.6.0 to v0.6.3 stratified LongBench v2 dev96 progression](../assets/bench-dev96-progression.svg)

| Band | Items | `v0.6.0` | `v0.6.1` | `v0.6.2` | **`v0.6.3`** | Delta (`v0.6.3` vs `v0.6.0`) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: |
| **`<= 64K`** | 32 | `53.1%` (`17/32`) | `56.3%` (`18/32`) | `56.3%` (`18/32`) | **`62.5%` (`20/32`)** | **`+9.4 pp`** |
| **`64K–128K`** | 32 | `43.8%` (`14/32`) | `53.1%` (`17/32`) | `56.3%` (`18/32`) | **`59.4%` (`19/32`)** | **`+15.6 pp`** |
| **`128K–256K`** | 20 | `65.0%` (`13/20`) | `75.0%` (`15/20`) | `75.0%` (`15/20`) | **`75.0%` (`15/20`)** | **`+10.0 pp`** |
| **`256K–512K`** | 12 | `58.3%` (`7/12`) | `58.3%` (`7/12`) | `75.0%` (`9/12`) | **`75.0%` (`9/12`)** | **`+16.7 pp`** |
| **Total (`dev96`)** | **96** | **`53.1%` (`51/96`)** | **`59.4%` (`57/96`)** | **`62.5%` (`60/96`)** | **`65.6%` (`63/96`)** | **`+12.5 pp` (`+23.5%` rel)** |

---

## Cross-Model Verification (`v0.6.3`: MoE `Qwen4-35B-A3B` vs. Dense `Qwen3.8-27B`)

Same `narmer v0.6.3` binary, fixed KV frame (`10,240` on `dev96`, `4,096` on `NoLiMa 64K`), and zero-copy HIP Tier-1 backend on AMD Radeon AI PRO R9700 (`gfx1201`), across two distinct unmodified model architectures — sparse MoE `Qwen4-35B-A3B-exlr8-k4` (`10` global GQA layers × `2` KV heads × `256`d) and dense `Qwen3.8-27B` (`qwen3.8-27b-exlr8-bit235`, 2.35 bpw, `16` global GQA layers × `4` KV heads × `256`d):

![Narmer v0.6.3 cross-model comparison of Qwen4-35B-A3B and dense Qwen3.8-27B](../assets/bench-cross-model-v063.svg)

| Metric / Slice | `Qwen4-35B-A3B-exlr8-k4` (MoE) | **`Qwen3.8-27B` (`exlr8-bit235`, Dense)** |
| --- | :---: | :---: |
| **Synthetic 6-task suite** | `6/6` (`100%`) | **`6/6` (`100%`)** (`9.72 GiB`, `195.9 ms` reh) |
| **`dev96` Total (`<= 512K`, `0` skip)** | **`65.6%` (`63/96`)** | **`55.2%` (`53/96`)** |
| — `<= 64K` (`32` items, `StreamingAndOrbital`) | **`62.5%` (`20/32`)** | `46.9%` (`15/32`) |
| — `64K–128K` (`32` items, `FieldAndOrbital`) | **`59.4%` (`19/32`)** | `53.1%` (`17/32`) |
| — `128K–256K` (`20` items, `FieldAndOrbital`) | **`75.0%` (`15/20`)** | **`70.0%` (`14/20`)** |
| — `256K–512K` (`12` items, `FieldAndOrbital`) | **`75.0%` (`9/12`)** | `58.3%` (`7/12`) |
| — `dev96` Domains (`Code` / `Struct` / `Dialog`) | `75.0%` / `80.0%` / `75.0%` | **`87.5%` (`7/8`)** / **`80.0%` (`8/10`)** / **`75.0%` (`3/4`)** |
| — `dev96` Domains (`Single` / `Multi` / `ICL`) | `67.6%` / `57.1%` / `58.3%` | `50.0%` (`17/34`) / `46.4%` (`13/28`) / `41.7%` (`5/12`) |
| — `dev96` VRAM / Avg Rehydrate / Decode | `20.45 GiB` · `1,011.6 ms` · `75.3 tok/s` | **`10.78 GiB`** · `2,851.4 ms` · `24.3 tok/s` |
| **`NoLiMa 64K` (`68` cases, implicit recall)** | **`61.8%` (`42/68`)** (`2.33×` Full-KV) | **`60.3%` (`41/68`)** (`2.28×` Full-KV) |
| — `NoLiMa 64K` Recall Hit / Accuracy When Recalled | `44/68` (`64.7%`) · **`42/44` (`95.5%`)** | `44/68` (`64.7%`) · **`41/44` (`93.2%`)** |
| — `NoLiMa 64K` Combined One-Hop (`34` cases) | `82.4%` (`28/34`) | **`88.2%` (`30/34`)** (`hard:onehop 2/2`, `std:onehop 28/32`) |
| — `NoLiMa 64K` VRAM / Avg Rehydrate / Decode | `20.18 GiB` · `307.9 ms` · `76.6 tok/s` | **`10.03 GiB`** · `1,094.4 ms` · `24.3 tok/s` |

---

## Full `503/503` LongBench v2 Scorecard (`v0.6.0` vs `v0.5.1` vs Full-KV)

Evaluated across **all 503 LongBench v2 items** (`135.05M` total context tokens, max single item **`4,523,227` tokens**, `0` skipped items, flat **`20.45 GiB`** VRAM on R9700 / **`20.32 GiB`** on GB10, **`964.6 ms`** overall average rehydration latency, **`75.8 tok/s`** R9700 average decode).

### By Context Length Band

| Band | Items | Full-KV Parent (`Swift-Qwen4`) | `v0.5.1` Raw | `v0.5.1` + Profiler | **`v0.6.0`** | `v0.6.0` vs `v0.5.1` (raw / patched) | Avg Rehydrate (`v0.6.0`) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **`<= 64K`** | 182 | `65.4%` (`119/182`, `4` skip; `66.9%` eval) | `53.3%` (`97`) | `57.1%` (`104`) | **`60.4%` (`110/182`)** | **`+7.1 pp` / `+3.3 pp`** | `882.5 ms` |
| **`64K–128K`** | 96 | *(see matched 48-item slice below)* | `42.7%` (`41`) | `42.7%` (`41`) | **`50.0%` (`48/96`)** | **`+7.3 pp` / `+7.3 pp`** | `978.7 ms` |
| **`128K–256K`** | 122 | *(skips `> 262K` items)* | `57.4%` (`70`) | `58.2%` (`71`) | **`54.1%` (`66/122`)** | `-3.3 pp` / `-4.1 pp` | `997.5 ms` |
| **`256K–512K`** | 48 | `0%` *(hard `262K` limit / OOM)* | `47.9%` (`23`) | `47.9%` (`23`) | **`58.3%` (`28/48`)** | **`+10.4 pp` / `+10.4 pp`** | `1,028.2 ms` |
| **`> 512K` (to `4.52M`)** | 55 | `0%` *(hard `262K` limit / OOM)* | `61.8%` (`34`) | `61.8%` (`34`) | **`58.2%` (`32/55`)** | `-3.6 pp` / `-3.6 pp` | `1,083.6 ms` |
| **Combined `> 256K`** | 103 | `0%` *(cannot run)* | `55.3%` (`57`) | `55.3%` (`57`) | **`58.3%` (`60/103`)** | **`+2.9 pp` / `+2.9 pp`** | `1,057.8 ms` |
| **Full `503/503` Total** | **503** | *OOM / hard cap past `262K`* | **`52.7%` (`265`)** | **`54.3%–54.7%` (`273–275`)** | **`56.5%` (`284/503`)** | **`+3.8 pp` / `+1.8–2.2 pp`** | **`964.6 ms`** |

*Note on `v0.5.1` patched totals: the archived per-band files reconstruct `273/503` (`54.27%`), while the `v0.5.1` release notes combined an additional Track 3C dialogue rerun for `275/503` (`54.67%`). `v0.6.0` is a single unified, unpatched codebase across all 503 items (`284/503 = 56.46%`).*

### Ultra-Long Thresholds (by Actual Tokenized Context Length)

| Threshold (Actual Tokens) | Items | Full-KV Parent | `v0.5.1` | **`v0.6.0`** | VRAM (`narmer`) |
| --- | ---: | :---: | :---: | :---: | ---: |
| **`> 1,000,000` tokens** | 33 | `0%` (OOM) | `63.6%` (`21/33`) | **`60.6%` (`20/33`)** | `20.45 GiB` |
| **`> 2,000,000` tokens** | 14 | `0%` (OOM) | `57.1%` (`8/14`) | **`50.0%` (`7/14`)** | `20.45 GiB` |
| **`> 3,000,000` tokens** *(up to `4.52M`)* | 8 | `0%` (OOM) | `62.5%` (`5/8`) | **`62.5%` (`5/8`)** | `20.45 GiB` |

### By Domain (All 503 Items — Zero Regressions Across All 6 Domains)

![LongBench v2 accuracy by domain across full 503 and stratified dev96](../assets/bench-longbench-domains.svg)

| Domain | Items | `v0.5.1` Raw | `v0.5.1` + Profiler | **`v0.6.0`** | Delta vs Raw `v0.5.1` |
| --- | ---: | :---: | :---: | :---: | :---: |
| **Code Repository Understanding** | 50 | `68.0%` (`34`) | `68.0%` (`34`) | **`70.0%` (`35/50`)** | `+2.0 pp` (`+1`) |
| **Long-dialogue History Understanding** | 39 | `41.0%` (`16`) | `61.5%` (`24`) | **`66.7%` (`26/39`)** | **`+25.6 pp` (`+10`)** |
| **Long In-context Learning** | 81 | `56.8%` (`46`) | `56.8%` (`46`) | **`60.5%` (`49/81`)** | **`+3.7 pp` (`+3`)** |
| **Long Structured Data Understanding** | 33 | `48.5%` (`16`) | `48.5%` (`16`) | **`57.6%` (`19/33`)** | **`+9.1 pp` (`+3`)** |
| **Single-Document QA** | 175 | `52.6%` (`92`) | `52.6%` (`92`) | **`52.6%` (`92/175`)** | `±0.0 pp` (`0`) |
| **Multi-Document QA** | 125 | `48.8%` (`61`) | `48.8%` (`61`) | **`50.4%` (`63/125`)** | **`+1.6 pp` (`+2`)** |

### By Difficulty (All 503 Items)

| Difficulty | Items | `v0.5.1` Raw | `v0.5.1` + Profiler | **`v0.6.0`** | Delta vs Raw `v0.5.1` |
| --- | ---: | :---: | :---: | :---: | :---: |
| **Easy** | 192 | `55.2%` (`106`) | `56.8%` (`109`) | **`59.9%` (`115/192`)** | **`+4.7 pp` (`+9`)** |
| **Hard** | 311 | `51.1%` (`159`) | `52.7%` (`164`) | **`54.3%` (`169/311`)** | **`+3.2 pp` (`+10`)** |

---

## Head-to-Head vs. Unmodified Full-KV Parent

Exact matched-item comparisons against uncompressed Full-KV `Swift-Qwen4-35B-A3B` measured on NVIDIA RTX PRO 6000 Blackwell (`96 GiB`):

![Head-to-head comparison of narmer fixed KV vs unmodified Full-KV parent](../assets/bench-fullkv-comparison.svg)

| Matched Slice / Benchmark | Unmodified Full-KV Parent | `narmer v0.5.1` | **`narmer v0.6.0`** | `v0.6.0` vs Full-KV | VRAM (`narmer` vs Full-KV) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **LongBench v2 `<= 64K`** (`182` items) | `65.4%` overall (`119/182`, `4` skip; `66.9%` eval) | `58.2%` (`106/182`) | **`60.4%` (`110/182`, `0` skip)** | **`92.4%` of parent** (`-5.0 pp` overall) | `20.45` vs `~27 GiB` |
| **LongBench v2 `64K–128K`** (matched `48` items) | `54.2%` (`26/48`, `27.01 GiB` RTX PRO 6000) | `52.1%` (`25/48`) | **`60.4%` (`29/48`, `0` skip)** | **`+6.2 pp` ahead of Full-KV** (`+3` items) | `20.45` vs `27.01 GiB` |
| **LongBench v2 `128K–256K`** (matched `24` items) | `58.3%` overall (`14/24`, `3` skip; `66.7%` on 21 eval) | `62.5%` (`15/24`) | `54.2%` (`13/24`, `0` skip; `12/21 = 57.1%` on FK-eval subset) | `-4.1 pp` overall (`0` skip vs `3` skip) | `20.32` vs `OOM >262K` |
| **LongBench v2 `> 256K` to `4.52M`** (`103` items) | `0%` *(hard `262K` cap / OOM)* | `55.3%` (`57/103`) | **`58.3%` (`60/103`, `0` skip)** | **Full-KV cannot run** | `20.45 GiB` flat |
| **NoLiMa `64K`** (all `68` cases, implicit recall) | `26.5%` (`18/68`, attention diluted) | `58.8%` (`40/68`) | **`61.8%` (`42/68`, `0` skip, `onehop 84.4%`)** | **`+35.3 pp` (`2.33×` parent)** | `20.32 GiB` |
| **System / `<tools>` overflow** (`16.5K` sys + 12 tools, `frame_ctx = 1,536`) | — | `100%` (`6/6`) | **`100%` (`6/6`, `88–183 ms` Turn-1 reh)** | Multi-format XML/Gemini/MCP | `20.18 GiB` |

- **Tier-1 gist-well ablation (controlled A/B on Tessera, `v0.5.0`+):** Adding Tier-1 gist wells (`FieldAndOrbital`) outperforms zero-gist `StreamingAndOrbital` monotonically past `64K`: **`+10.4 pp`** on `64K–128K` (`52.1%` vs `41.7%`) and **`+12.5 pp`** on `128K–256K` (`62.5%` vs `50.0%`).

---

## Multi-Hardware Verification Matrix

### NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GiB, CUDA 12.8) — `v0.6.0` End-to-End & Scaling

1. **`v0.6.0` Native `sm_120` CUDA Parity & End-to-End Unmodified Base `Qwen4-35B-A3B-exlr8-k4` (Tessera, zero-copy `CudaZeroCopyField`):**
   - **Unit & GPU parity:** `65/65` workspace release tests + **`9/9` `narmer-gpu --features cuda` Blackwell `sm_120` parity tests PASS** (`0.55s`, `<= 2.38e-7` F32 error, zero-copy BF16/FP16 parity, Gemma 4 `ProportionalHalf`, `CudaDenseScorer`, `CudaFieldCompactor`).
   - **Live synthetic suite (6 tasks):** **`6/6` (`100%`)**, `18.44 GiB` VRAM, `161.1 ms` avg rehydration, **`137.4 tok/s`** single-slot decode.
   - **LongBench v2 `64K–128K` (48 items, unmodified base `Qwen4-35B-A3B`):** **`24/48` (`50.0%`, `0` skipped)**, `18.44 GiB` VRAM, **`761.3 ms`** avg rehydration, **`139.0 tok/s`** decode (`Long ICL 7/10`, `Structured Data 6/10`, `Code 5/9`).
   - **LongBench v2 `128K–256K` (24 items, unmodified base `Qwen4-35B-A3B`):** **`12/24` (`50.0%`, `0` skipped)**, `18.44 GiB` VRAM, **`590.0 ms`** avg rehydration, **`138.9 tok/s`** decode (`Code 3/4 = 75%`, `Long ICL 3/4 = 75%`).
   - **`narmer-bench` (`32,768` tokens, `3L × 128d`):** `59,403 tok/s` (`Field+Orbital`, `524.2 KB` vs `48.0 MB` Full-KV), `64,315 tok/s` (`FieldOnly`), `452,695 tok/s` (`StreamingBase`).

2. **Multi-Slot Scaling & DFlash2 (`Qwen4-35B-A3B-exlr8-k4`, `bf16` KV + `DFlash2`, Full-KV `262K` vs Bounded-KV `1M`):**

| Context / Concurrency | Full-KV Parent (TTFT · Decode · VRAM) | **Bounded-KV + DFlash2 (TTFT · Decode · VRAM)** |
| --- | :---: | :---: |
| **`14K` tokens** (1 slot) | `1.96 s` · `116.4 tok/s` · `26.73 GiB` | `3.08 s` · `112.0 tok/s` · **`20.89 GiB`** |
| **`112K` tokens** (1 slot) | `10.42 s` · `143.5 tok/s` · `26.84 GiB` | `17.91 s` · `121.2 tok/s` · **`21.01 GiB`** |
| **`224K` tokens** (1 slot) | `20.85 s` · `134.1 tok/s` · `26.89 GiB` | `35.08 s` · **`132.0 tok/s`** · **`21.07 GiB`** |
| **`448K` tokens** (1 slot) | *Hard `HTTP 400` wall (`> 262K`)* | `70.90 s` (`6,316` prefill) · **`143.1 tok/s`** · **`21.13 GiB`** |
| **`896K` tokens** (1 slot) | *Hard `HTTP 400` wall (`> 262K`)* | `141.65 s` (`6,323` prefill) · **`128.3 tok/s`** · **`21.18 GiB`** |
| **8 concurrent slots (`8 × 36.6K = 293K`)** | *OOM on 24–32 GiB GPUs* | **`21.88 GiB` peak VRAM** (`170.5 tok/s` un-drafted / `158.6 tok/s` DFlash2 @ 8 slots) |

### AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB, ROCm) — `Swift-Qwen4-35B-A3B` + DFlash2 (Hipfire)

12-task long-context recall & multi-step reasoning suite:

| Context | Mode | KV Cache Size | VRAM | End-to-End Wall | Recall Latency | Decode Speed | Score |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 64K | Full KV (FP8 + DFlash2) | 1,285 MB | 26.73 GiB | 27.7 s | — | 239.6 tok/s | 12 / 12 |
| 64K | **narmer (`2,048` ctx + DFlash2)** | **20.3 MB (63.2× smaller)** | **24.29 GiB** | **19.5 s** | **58.2 ms** | **282.2 tok/s** | **12 / 12** |
| 256K | **narmer (`2,048` ctx + DFlash2)** | **19.2 MB (260.7× smaller)** | **24.30 GiB** | **57.2 s** | **58.1 ms** | **290.2 tok/s** | **12 / 12** |
| **1M** | Full KV (FP8 + DFlash2) | ~20.0 GB | **OOM** | — | — | — | — |
| **1M** | **narmer (`2,048` ctx + DFlash2)** | **20.2 MB (991.8× smaller)** | **24.29 GiB** | **210.1 s (4,871 tok/s)** | **57.9 ms** | **277.1 tok/s** | **12 / 12** |

### NVIDIA GB10 (`sm_121`, CUDA) & AMD R9700 (`gfx1201`, ROCm) — `64K` to `4M` (Tessera `Swift-Qwen4-35B-A3B`)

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

### NVIDIA GeForce RTX 5070 Ti (`sm_120`, 16 GiB, Windows 11 CUDA 13.5) — `Gemma-4-E4B` (`ProportionalHalf` RoPE)

6-task `narmer-eval` suite (`BF16` KV, `4` global `512d` layers + `35` sliding-window layers, `CudaFieldCompactor`):

| Context | Mode | KV Cache Size | VRAM | End-to-End Wall | Effective Ingest | Recall Latency | Decode Speed | Score |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 8K | Full-KV Baseline (`12,288` ctx) | 128.3 MB (1.0×) | 3.25 GiB | 4.7 s | 1,747 tok/s | — | 67.9 tok/s | **6 / 6** |
| 8K | Streaming Baseline (`2,048` ctx) | 5.4 MB (23.9×) | 3.19 GiB | 3.5 s | 2,341 tok/s | — | 105.5 tok/s | 0 / 6 |
| 8K | **narmer (`2,048` frame)** | **13.0 MB (9.9× smaller)** | **3.19 GiB** | **4.2 s** | **1,959 tok/s** | **52.8 ms** | **120.2 tok/s (+77%)** | **6 / 6** |
| 64K | **narmer (`4,096` frame, CUDA compact)** | **12.4 MB (80.2× smaller)** | **3.29 GiB** | **19.4 s** | **3,277 tok/s** | **52.1 ms** | **116.7 tok/s** | **6 / 6** |
| 256K | **narmer (`4,096` frame)** | **13.0 MB (306.9× smaller)** | **3.29 GiB** | **70.4 s** | **3,616 tok/s** | **53.7 ms** | **118.5 tok/s** | **6 / 6** |
| **1M** | Full-KV Baseline | ~15.95 GB | **OOM (16 GiB)** | — | — | — | — | — |
| **1M** | **narmer (`4,096` frame, CUDA compact)** | **12.4 MB (1,288.7× smaller)** | **3.29 GiB** | **286.7 s** | **3,562 tok/s** | **52.1 ms** | **117.9 tok/s** | **6 / 6** |

---

## Core & GPU Kernel Microbenchmarks

Measured on Qwen4 global-attention geometry (`10` global layers × `2` KV heads × `256` head dim, `gist_cap = 384`, `bridge_cap = 96`) with `O(N)` bilinear Gram updates and zero-copy GPU compaction:

| Operation | Hardware | Latency / Throughput |
| --- | --- | ---: |
| `narmer-core` parallel ingest (`AVX-512F` + `O(N)` Gram) | x86-64 CPU (Ryzen 9 9900X3D) | **44,000–46,800 tok/s** |
| `narmer-core` parallel ingest (`NEON` + `O(N)` Gram) | ARM64 Cortex-X925 | **34,342 tok/s** |
| `narmer-core` 20-head interleaved materialize (`AVX-512F` RoPE) | x86-64 CPU (Ryzen 9 9900X3D) | **0.43 ms** (`0.31 ms` best) |
| `narmer-core` 10K × 1024d dense recall (1-query / 5-query RRF, `AVX-512F` slab) | x86-64 CPU (Ryzen 9 9900X3D) | **0.29 ms** / **1.24 ms** |
| `narmer-gpu` zero-copy cycle (`HipZeroCopyField`, BF16/FP16/FP32, `0` PCIe K/V) | AMD Radeon AI PRO R9700 (`gfx1201`) | **560–583 µs** compact / **746–760 µs** full cycle (**128.7K tok/s**, `0` spills) |
| `narmer-gpu` zero-copy cycle (`CudaZeroCopyField`, BF16/FP16/FP32, `0` PCIe K/V) | NVIDIA GB10 (`sm_121`, Linux) | **777–813 µs** compact / **1.01–1.11 ms** full cycle (**94.9K tok/s**) |
| `narmer-gpu` fused batched 20-head compaction (CUDA) | NVIDIA GeForce RTX 5070 Ti (`sm_120`, Windows 11) | **669 µs** (`725 µs` full 3-stage async pipeline) |

---

## Reproducing Local Benchmarks & Parity Tests

```bash
# Workspace unit, integration, and C99 FFI smoke tests (74 tests, zero external deps)
cargo test --workspace --release

# Synthetic long-context CPU throughput benchmark
cargo run --release -p narmer-cli -- --tokens 32768

# ROCm/HIP zero-copy GPU parity (9/9 tests)
cargo test -p narmer-gpu --features rocm --release

# CUDA zero-copy GPU parity (9/9 tests, Linux or Windows MSVC)
cargo test -p narmer-gpu --features cuda --release

# Zero-copy GPU compaction cycle benchmark
cargo run --release -p narmer-gpu --features rocm --example zero_copy_bench
cargo run --release -p narmer-gpu --features cuda --example zero_copy_bench
```
