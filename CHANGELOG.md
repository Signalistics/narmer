# Changelog

## [0.3.1] - 2026-12-14

### Added
- `narmer-core`, `narmer-gpu`: Added deferred bridge-drain + external merge hooks in `narmer-core` and reusable `CudaFieldCompactor` in `narmer-gpu` (with automatic `>1024`-well round splitting), plus `rocm_proportional_half_gemma4_parity` and `cuda_field_compactor_end_to_end_parity` tests, verified on RTX 5070 Ti (`sm_120`, Windows 11 CUDA 13.5) with Gemma 4 E4B up to 1M tokens (`3.29 GiB` VRAM, `6/6`).
- `narmer-core`: Added true Okapi BM25 document-length normalization (`content_word_count` on `RecordMeta`, `OrbitalStore::avg_content_words`, `k1 = 1.2`, `b = 0.65`).
- `narmer-core`: Added Stage-5 Maximal Marginal Relevance (`NarmerConfig::recall_mmr_lambda`, default `0.78`) diversity reranking using resident L2 embeddings.
- `narmer-core`: Added running corpus embedding centroid tracking (`OrbitalStore::embedding_centroid_unit`) and peak-adaptive dual-channel raw + document-centroid hubness-removed cosine RRF (`0.35×`–`1.15×` secondary channel, `beta = 0.95`).
- `narmer-core`: Added Stage-4 bounded content-word bigram/phrase matching bonus and unit test coverage for BM25 length normalization, MMR diversity, and centroid hubness removal.

### Changed
- `narmer-core`: Added top-6 query-IDF coverage gating for lexical RRF, tightened default `recall_rrf_k` (`60.0 → 24.0`), raised above-floor cosine margin contrast, widened the semantic candidate pool (`48 → 192`), and damped Stage-2 entity fanout (`0.55 → 0.35`) when hybrid dense recall is active.
- End-to-end R9700 qualification (`Swift-Qwen4-35B-A3B` + DFlash2): NoLiMa 64K retrieval Recall@12 rose from `73.5%` to **`95.6%`** (`65/68`; **`85.3%`** live LLM end-to-end across all 68 cases at `25.18 GiB`, zero VRAM growth from 16K's **`91.2%`**), and LongBench v2 (`<=64K`, 24 stratified items) reached **`50.0%` (`12/24`, `6/12` dev + `6/12` unseen held-out)** at `268.6 tok/s` vs Full-KV control `60.9%` (`14/23`, `238.9 tok/s`), beating Full-KV on Code Repository (`5/5` vs `4/5`) and Single-Document QA (`3/4` vs `2/4`).

### Fixed
- `narmer-gpu`: Fixed multi-threaded GPU scratch reallocation race in `narmer_field.cu` and `narmer_field.hip` with `std::mutex` + pre-free device synchronization.

## [0.3.0] - 2026-12-14

### Added
- `narmer-core`, `narmer-ffi`, `narmer-gpu`: Added `RopeLayout::ProportionalHalf` (`NM_ROPE_PROPORTIONAL_HALF = 2`) for Gemma 4 global attention (`(k, k + head_dim/2)` pairs with `head_dim` frequency denominator and split NOPE bands).
- `narmer-gpu`: Added fused persistent-workgroup bilinear-Gram compaction, batched multi-head `inv_rope`/`merge_to_budget`/`materialize` kernels (`grid = num_heads`), and async `*_on_stream` wrappers for both HIP and CUDA.
- `narmer-gpu`: Added automatic local GPU arch detection (`amdgpu-arch` / `rocminfo` for ROCm, `nvidia-smi` for CUDA) and Windows MSVC (`nvcc -Xcompiler /MD`, `lib.exe`, `%CUDA_PATH%\lib\x64`) build support verified on Windows 11 + RTX 5070 Ti (`sm_120`).

### Changed
- `narmer-core`: Replaced per-merge `O(N · D)` dot-product recomputation with exact `O(N)` bilinear Gram updates on CPU, raising Qwen4-geometry ingestion throughput to **`46,825 tok/s`** (x86-64) and **`34,342 tok/s`** (ARM64 Cortex-X925).
- `narmer-gpu`: Fused persistent-workgroup bilinear-Gram compaction lowered single-head compaction latency to **`700 µs`** on R9700 (`gfx1201`, `0` VGPR spills / `0` scratch across all 18 kernels) and **`580 µs`** on NVIDIA GB10 (`sm_121`).

## [0.2.0] - 2026-12-14

### Added
- `narmer-core`: Opt-in hybrid semantic + BM25 orbital recall via Reciprocal Rank Fusion (`select_for_recall_hybrid`, `select_for_recall_multi_query`, `NarmerSession::begin_user_turn_with_embedding`, `NarmerSession::begin_user_turn_with_embeddings`, `NarmerSession::commit_user_turn_memory_with_embedder`, `NarmerSession::commit_passage`, resident L2-normalized embeddings on `OrbitalStore`, top-2 adjacent-passage continuity expansion, and `NarmerConfig` RRF / `orbital_store_all` tuning fields) while preserving zero external dependencies.
- `narmer-core`: Zero-transpose planar ingestion and parallel multi-head materialization APIs (`push_token_batch_planar`, `materialize_all_dense`, `materialize_layers_dense_interleaved`).
- `narmer-core`: Runtime-dispatched `AVX-512F` and `AVX2+FMA` (`x86_64`) plus `NEON` `vfmaq_f32` (`aarch64`) `dot_slice` SIMD kernels with zero external dependencies.
- `narmer-gpu`: Native CUDA runtime bindings (`--features cuda`, `crates/narmer-gpu/src/cuda.rs`, `tests/cuda_parity.rs`) verified on `NVIDIA GB10` (`sm_121`).
- `narmer-gpu`: Reusable HIP Graph and CUDA Graph capture/replay cache for `merge_to_budget`, plus coalesced `float4` distance updates and 1-wave shuffle-only `nm_update_row_best_after_merge`.

### Changed
- `narmer-core`: Replaced `O(B · N²)` pairwise merge scans with a persisted incremental per-row minimum cache (`O(B · N)`), flat contiguous `k_unit_flat` storage, L1-resident SoA well metadata, bit-exact integer-mass `LN_INT_LUT`, per-head vector recycling, inverse-RoPE unit-step recurrence, and pre-rotated anchor caching — raising Qwen4-geometry ingestion throughput by **23.2×** (`1,526 → 35,363 tok/s` on x86-64; `22,944 tok/s` on ARM64) and cutting 20-head frame materialization by **9.7×** (`9.57 → 0.95–0.99 ms`).
- `narmer-gpu`: Reduced 20-head GPU compaction latency by **27.7×** on `gfx1201` (`44,036 → 1,591 µs`, `0` VGPR spills / `0` scratch) and achieved **`935 µs`** on `NVIDIA GB10` (`sm_121`).

### Fixed
- `narmer-core`: Prevented Stage-2 multi-hop entity-link expansion from echo-accumulating scores across recurring entity clusters and displacing top-ranked unique records (`entry.max(boost)` instead of additive accumulation).
- `narmer-core`: Switched Stage-5 recall token budgeting to char-aware estimates (`max(chars/3, words*4/3) + wrapper`) so dense code, JSON, and tabular passages do not underestimate BPE token length and get truncated downstream.
- `narmer-ffi`: Documented `# Safety` preconditions on all exported `extern "C"` functions so `cargo clippy --workspace --all-targets` builds cleanly with zero warnings.

## [0.1.0] - 2026-12-13

### Added
- `narmer-core`: Zero-dependency Rust implementation of Tier 1 fixed-frame pre-RoPE semantic fields (forward/inverse/composed RoPE for `RotateHalf` and `Interleaved` with partial `NOPE` support, bounded age-mapped frame layout with monotonic minimum-gap spacing, dense frame mode, online spherical topic codebook, incremental `O(N · D)` cached merge-cost matrix with sharpness preservation and monopoly release, and log-mass attention bias) and Tier 2 disk-paged orbital memory (statement segmentation, NLL surprisal write gate, update/supersede chain linking, multi-hop entity/variable graph recall, and Space-Saving frequency sketch).
- `narmer-gpu`: 6 ROCm/HIP (`gfx11`/`gfx12`) and CUDA (`sm_80`–`sm_121`) kernels including async indirect multi-step GPU merging (`nm_reduce_row_best`, `nm_merge_pair_indirect`), optional `--features rocm` native HIP runtime bindings, and live R9700 numerical parity tests (`0` VGPR spills, `0` scratch).
- `narmer-ffi` + `include/narmer.h`: C99 ABI (`rlib`/`staticlib`/`cdylib`) verified with `-std=c99 -Wall -Wextra -Werror` and Zig 0.17.0 / C integration tests.
- `narmer-cli`: Synthetic long-context ablation benchmark (`narmer-bench`).
- `docs/INTEGRATION.md`: Four-hook engine integration guide for Rust, Zig, C, and C++ inference engines.
