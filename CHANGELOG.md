# Changelog

## [0.1.0] - 2026-12-13

### Added
- `narmer-core`: Zero-dependency Rust implementation of Tier 1 fixed-frame pre-RoPE semantic fields (forward/inverse/composed RoPE for `RotateHalf` and `Interleaved` with partial `NOPE` support, bounded age-mapped frame layout with monotonic minimum-gap spacing, dense frame mode, online spherical topic codebook, incremental `O(N · D)` cached merge-cost matrix with sharpness preservation and monopoly release, and log-mass attention bias) and Tier 2 disk-paged orbital memory (statement segmentation, NLL surprisal write gate, update/supersede chain linking, multi-hop entity/variable graph recall, and Space-Saving frequency sketch).
- `narmer-gpu`: 6 ROCm/HIP (`gfx11`/`gfx12`) and CUDA (`sm_80`–`sm_121`) kernels including async indirect multi-step GPU merging (`nm_reduce_row_best`, `nm_merge_pair_indirect`), optional `--features rocm` native HIP runtime bindings, and live R9700 numerical parity tests (`0` VGPR spills, `0` scratch).
- `narmer-ffi` + `include/narmer.h`: C99 ABI (`rlib`/`staticlib`/`cdylib`) verified with `-std=c99 -Wall -Wextra -Werror` and Zig 0.17.0 / C integration tests.
- `narmer-cli`: Synthetic long-context ablation benchmark (`narmer-bench`).
- `docs/INTEGRATION.md`: Four-hook engine integration guide for Rust, Zig, C, and C++ inference engines.
