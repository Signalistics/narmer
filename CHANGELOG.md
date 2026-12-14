# Changelog

## [Unreleased]

### Added
- `narmer-core`: Optional hybrid semantic + BM25 orbital recall via Reciprocal Rank Fusion (`select_for_recall_hybrid`, `NarmerSession::begin_user_turn_with_embedding`, `NarmerSession::commit_user_turn_memory_with_embedder`, `NarmerSession::commit_passage`, resident L2-normalized embeddings on `OrbitalStore`, and `NarmerConfig` RRF / `orbital_store_all` tuning fields) while keeping zero external dependencies and preserving legacy lexical behavior when no embeddings are supplied.

### Fixed
- `narmer-core`: Prevented Stage-2 multi-hop entity-link expansion from echo-accumulating scores across recurring entity clusters and displacing top-ranked unique records (`entry.max(boost)` instead of additive accumulation).

## [0.1.0] - 2026-12-13

### Added
- `narmer-core`: Zero-dependency Rust implementation of Tier 1 fixed-frame pre-RoPE semantic fields (forward/inverse/composed RoPE for `RotateHalf` and `Interleaved` with partial `NOPE` support, bounded age-mapped frame layout with monotonic minimum-gap spacing, dense frame mode, online spherical topic codebook, incremental `O(N · D)` cached merge-cost matrix with sharpness preservation and monopoly release, and log-mass attention bias) and Tier 2 disk-paged orbital memory (statement segmentation, NLL surprisal write gate, update/supersede chain linking, multi-hop entity/variable graph recall, and Space-Saving frequency sketch).
- `narmer-gpu`: 6 ROCm/HIP (`gfx11`/`gfx12`) and CUDA (`sm_80`–`sm_121`) kernels including async indirect multi-step GPU merging (`nm_reduce_row_best`, `nm_merge_pair_indirect`), optional `--features rocm` native HIP runtime bindings, and live R9700 numerical parity tests (`0` VGPR spills, `0` scratch).
- `narmer-ffi` + `include/narmer.h`: C99 ABI (`rlib`/`staticlib`/`cdylib`) verified with `-std=c99 -Wall -Wextra -Werror` and Zig 0.17.0 / C integration tests.
- `narmer-cli`: Synthetic long-context ablation benchmark (`narmer-bench`).
- `docs/INTEGRATION.md`: Four-hook engine integration guide for Rust, Zig, C, and C++ inference engines.
