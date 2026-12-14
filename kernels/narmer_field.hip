// ROCm/HIP entry translation unit for narmer GPU kernels (gfx11 / gfx12 RDNA4).
// Compile with: hipcc --offload-arch=gfx1201 -O3 -shared -fPIC narmer_field.hip -o libnarmer_hip.so
// Or JIT via hiprtc using NARMER_COMMON_H + NARMER_HIP_SRC.
// Copyright (c) 2026 Signalistics (MIT License).

#define __HIP_PLATFORM_AMD__ 1
#include "narmer_common.h"

namespace {
struct NmHipScratch {
    float* k_unit = nullptr;
    size_t k_unit_elems = 0;
    float* dist_mat = nullptr;
    size_t dist_elems = 0;
};

static NmHipScratch g_nm_hip_scratch;

static hipError_t nm_hip_ensure_scratch(size_t k_elems, size_t d_elems) {
    if (k_elems > g_nm_hip_scratch.k_unit_elems) {
        if (g_nm_hip_scratch.k_unit) (void)hipFree(g_nm_hip_scratch.k_unit);
        g_nm_hip_scratch.k_unit = nullptr;
        g_nm_hip_scratch.k_unit_elems = 0;
        hipError_t err = hipMalloc(&g_nm_hip_scratch.k_unit, k_elems * sizeof(float));
        if (err != hipSuccess) return err;
        g_nm_hip_scratch.k_unit_elems = k_elems;
    }
    if (d_elems > g_nm_hip_scratch.dist_elems) {
        if (g_nm_hip_scratch.dist_mat) (void)hipFree(g_nm_hip_scratch.dist_mat);
        g_nm_hip_scratch.dist_mat = nullptr;
        g_nm_hip_scratch.dist_elems = 0;
        hipError_t err = hipMalloc(&g_nm_hip_scratch.dist_mat, d_elems * sizeof(float));
        if (err != hipSuccess) return err;
        g_nm_hip_scratch.dist_elems = d_elems;
    }
    return hipSuccess;
}
} // namespace

extern "C" {

hipError_t nm_hip_launch_inv_rope_bridge(
    const float* k_post_batch,
    const float* stored_pos,
    const float* inv_freq,
    float* k_pre_out,
    float* k_norm_out,
    uint32_t batch_count,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout,
    hipStream_t stream
) {
    if (batch_count == 0u) return hipSuccess;
    uint32_t threads = (head_dim < 256u) ? ((head_dim < 64u) ? 64u : 128u) : 256u;
    hipLaunchKernelGGL(
        nm_inv_rope_bridge,
        dim3(batch_count, 1, 1),
        dim3(threads, 1, 1),
        0,
        stream,
        k_post_batch,
        stored_pos,
        inv_freq,
        k_pre_out,
        k_norm_out,
        head_dim,
        rotary_dim,
        rope_layout
    );
    return hipGetLastError();
}

hipError_t nm_hip_launch_materialize_frame(
    const float* k_src,
    const float* v_src,
    const float* delta_pos,
    const float* slot_mass,
    const float* inv_freq,
    float* k_frame_out,
    float* v_frame_out,
    float* attn_bias_out,
    uint32_t n_slots,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout,
    float mass_bias_alpha,
    hipStream_t stream
) {
    if (n_slots == 0u) return hipSuccess;
    uint32_t threads = (head_dim < 256u) ? ((head_dim < 64u) ? 64u : 128u) : 256u;
    hipLaunchKernelGGL(
        nm_materialize_frame_rope,
        dim3(n_slots, 1, 1),
        dim3(threads, 1, 1),
        0,
        stream,
        k_src,
        v_src,
        delta_pos,
        slot_mass,
        inv_freq,
        k_frame_out,
        v_frame_out,
        attn_bias_out,
        head_dim,
        rotary_dim,
        rope_layout,
        mass_bias_alpha
    );
    return hipGetLastError();
}

hipError_t nm_hip_launch_merge_to_budget(
    float* k_pre,
    float* v_gist,
    float* k_norm,
    float* mass,
    double* true_pos,
    float* read_ema,
    uint16_t* topics,
    NmPairResult* row_best,
    NmPairResult* global_best,
    uint32_t n_start,
    uint32_t target_cap,
    uint32_t head_dim,
    NmMergeParams params,
    hipStream_t stream
) {
    if (n_start <= target_cap) return hipSuccess;
    size_t k_elems = (size_t)n_start * head_dim;
    size_t d_elems = (size_t)n_start * n_start;
    hipError_t err = nm_hip_ensure_scratch(k_elems, d_elems);
    if (err != hipSuccess) return err;

    float* k_unit = g_nm_hip_scratch.k_unit;
    float* dist_mat = g_nm_hip_scratch.dist_mat;
    uint32_t norm_threads = (head_dim < 256u) ? ((head_dim < 64u) ? 64u : 128u) : 256u;

    hipLaunchKernelGGL(
        nm_normalize_k_unit,
        dim3(n_start, 1, 1),
        dim3(norm_threads, 1, 1),
        0,
        stream,
        k_pre,
        k_norm,
        k_unit,
        n_start,
        head_dim
    );
    hipLaunchKernelGGL(
        nm_init_dist_and_row_best,
        dim3(n_start, 1, 1),
        dim3(256u, 1, 1),
        0,
        stream,
        k_unit,
        mass,
        read_ema,
        topics,
        dist_mat,
        row_best,
        n_start,
        n_start,
        head_dim,
        params
    );

    for (uint32_t n = n_start; n > target_cap; --n) {
        hipLaunchKernelGGL(
            nm_reduce_and_merge_step,
            dim3(1u, 1, 1),
            dim3(256u, 1, 1),
            0,
            stream,
            k_pre,
            k_unit,
            v_gist,
            k_norm,
            mass,
            true_pos,
            read_ema,
            topics,
            row_best,
            global_best,
            n,
            head_dim,
            params.sharpness_mass_ratio
        );
        uint32_t new_n = n - 1u;
        if (new_n <= target_cap) break;

        uint32_t dist_blocks = (new_n + 7u) / 8u;
        hipLaunchKernelGGL(
            nm_update_dist_after_merge,
            dim3(dist_blocks, 1, 1),
            dim3(256u, 1, 1),
            0,
            stream,
            k_unit,
            global_best,
            dist_mat,
            new_n,
            n_start,
            head_dim
        );
        hipLaunchKernelGGL(
            nm_update_row_best_after_merge,
            dim3(new_n, 1, 1),
            dim3(64u, 1, 1),
            0,
            stream,
            dist_mat,
            mass,
            read_ema,
            topics,
            global_best,
            row_best,
            new_n,
            n_start,
            params
        );
    }
    return hipGetLastError();
}

} // extern "C"
