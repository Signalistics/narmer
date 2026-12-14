// CUDA entry translation unit for narmer GPU kernels (sm_80 .. sm_121).
// Compile with: nvcc -arch=sm_121 -O3 --shared -Xcompiler -fPIC narmer_field.cu -o libnarmer_cuda.so
// Or JIT via NVRTC using NARMER_COMMON_H + NARMER_CUDA_SRC.
// Copyright (c) 2026 Signalistics (MIT License).

#include "narmer_common.h"

#include <string.h>

namespace {
struct NmCudaGraphKey {
    const void* k_pre;
    const void* v_gist;
    const void* k_norm;
    const void* mass;
    const void* true_pos;
    const void* read_ema;
    const void* topics;
    const void* row_best;
    const void* global_best;
    const void* k_unit;
    const void* dist_mat;
    uint32_t n_start;
    uint32_t target_cap;
    uint32_t head_dim;
    NmMergeParams params;
};

struct NmCudaScratch {
    float* k_unit = nullptr;
    size_t k_unit_elems = 0;
    float* dist_mat = nullptr;
    size_t dist_elems = 0;
    cudaStream_t capture_stream = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    NmCudaGraphKey graph_key = {};
    bool has_graph = false;
};

static NmCudaScratch g_nm_cuda_scratch;

static void nm_cuda_invalidate_graph() {
    if (g_nm_cuda_scratch.has_graph && g_nm_cuda_scratch.graph_exec) {
        (void)cudaGraphExecDestroy(g_nm_cuda_scratch.graph_exec);
    }
    g_nm_cuda_scratch.graph_exec = nullptr;
    g_nm_cuda_scratch.has_graph = false;
}

static cudaError_t nm_cuda_ensure_scratch(size_t k_elems, size_t d_elems) {
    if (k_elems > g_nm_cuda_scratch.k_unit_elems) {
        nm_cuda_invalidate_graph();
        if (g_nm_cuda_scratch.k_unit) (void)cudaFree(g_nm_cuda_scratch.k_unit);
        g_nm_cuda_scratch.k_unit = nullptr;
        g_nm_cuda_scratch.k_unit_elems = 0;
        cudaError_t err = cudaMalloc(&g_nm_cuda_scratch.k_unit, k_elems * sizeof(float));
        if (err != cudaSuccess) return err;
        g_nm_cuda_scratch.k_unit_elems = k_elems;
    }
    if (d_elems > g_nm_cuda_scratch.dist_elems) {
        nm_cuda_invalidate_graph();
        if (g_nm_cuda_scratch.dist_mat) (void)cudaFree(g_nm_cuda_scratch.dist_mat);
        g_nm_cuda_scratch.dist_mat = nullptr;
        g_nm_cuda_scratch.dist_elems = 0;
        cudaError_t err = cudaMalloc(&g_nm_cuda_scratch.dist_mat, d_elems * sizeof(float));
        if (err != cudaSuccess) return err;
        g_nm_cuda_scratch.dist_elems = d_elems;
    }
    return cudaSuccess;
}

static void nm_cuda_enqueue_merge_kernels(
    float* k_pre,
    float* k_unit,
    float* v_gist,
    float* k_norm,
    float* mass,
    double* true_pos,
    float* read_ema,
    uint16_t* topics,
    float* dist_mat,
    NmPairResult* row_best,
    NmPairResult* global_best,
    uint32_t n_start,
    uint32_t target_cap,
    uint32_t head_dim,
    NmMergeParams params,
    cudaStream_t s
) {
    uint32_t norm_threads = (head_dim < 256u) ? ((head_dim < 64u) ? 64u : 128u) : 256u;
    nm_normalize_k_unit<<<dim3(n_start, 1, 1), dim3(norm_threads, 1, 1), 0, s>>>(
        k_pre, k_norm, k_unit, n_start, head_dim
    );
    nm_init_dist_and_row_best<<<dim3(n_start, 1, 1), dim3(256u, 1, 1), 0, s>>>(
        k_unit, mass, read_ema, topics, dist_mat, row_best, n_start, n_start, head_dim, params
    );
    for (uint32_t n = n_start; n > target_cap; --n) {
        nm_reduce_and_merge_step<<<dim3(1u, 1, 1), dim3(256u, 1, 1), 0, s>>>(
            k_pre, k_unit, v_gist, k_norm, mass, true_pos, read_ema, topics,
            row_best, global_best, n, head_dim, params.sharpness_mass_ratio
        );
        uint32_t new_n = n - 1u;
        if (new_n <= target_cap) break;

        uint32_t dist_blocks = (new_n + 7u) / 8u;
        nm_update_dist_after_merge<<<dim3(dist_blocks, 1, 1), dim3(256u, 1, 1), 0, s>>>(
            k_unit, global_best, dist_mat, new_n, n_start, head_dim
        );
        nm_update_row_best_after_merge<<<dim3(new_n, 1, 1), dim3(32u, 1, 1), 0, s>>>(
            dist_mat, mass, read_ema, topics, global_best, row_best, new_n, n_start, params
        );
    }
}
} // namespace

extern "C" {

cudaError_t nm_cuda_launch_inv_rope_bridge(
    const float* k_post_batch,
    const float* stored_pos,
    const float* inv_freq,
    float* k_pre_out,
    float* k_norm_out,
    uint32_t batch_count,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout,
    cudaStream_t stream
) {
    if (batch_count == 0u) return cudaSuccess;
    uint32_t threads = (head_dim < 256u) ? ((head_dim < 64u) ? 64u : 128u) : 256u;
    nm_inv_rope_bridge<<<dim3(batch_count, 1, 1), dim3(threads, 1, 1), 0, stream>>>(
        k_post_batch,
        stored_pos,
        inv_freq,
        k_pre_out,
        k_norm_out,
        head_dim,
        rotary_dim,
        rope_layout
    );
    return cudaGetLastError();
}

cudaError_t nm_cuda_launch_materialize_frame(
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
    cudaStream_t stream
) {
    if (n_slots == 0u) return cudaSuccess;
    uint32_t threads = (head_dim < 256u) ? ((head_dim < 64u) ? 64u : 128u) : 256u;
    nm_materialize_frame_rope<<<dim3(n_slots, 1, 1), dim3(threads, 1, 1), 0, stream>>>(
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
    return cudaGetLastError();
}

cudaError_t nm_cuda_launch_merge_to_budget(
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
    cudaStream_t stream
) {
    if (n_start <= target_cap) return cudaSuccess;
    size_t k_elems = (size_t)n_start * head_dim;
    size_t d_elems = (size_t)n_start * n_start;
    cudaError_t err = nm_cuda_ensure_scratch(k_elems, d_elems);
    if (err != cudaSuccess) return err;

    float* k_unit = g_nm_cuda_scratch.k_unit;
    float* dist_mat = g_nm_cuda_scratch.dist_mat;

    NmCudaGraphKey key = {
        k_pre, v_gist, k_norm, mass, true_pos, read_ema, topics, row_best, global_best,
        k_unit, dist_mat, n_start, target_cap, head_dim, params
    };

    if (g_nm_cuda_scratch.has_graph &&
        memcmp(&g_nm_cuda_scratch.graph_key, &key, sizeof(NmCudaGraphKey)) == 0) {
        return cudaGraphLaunch(g_nm_cuda_scratch.graph_exec, stream);
    }

    if (!g_nm_cuda_scratch.capture_stream) {
        (void)cudaStreamCreateWithFlags(&g_nm_cuda_scratch.capture_stream, cudaStreamNonBlocking);
    }
    if (g_nm_cuda_scratch.capture_stream) {
        nm_cuda_invalidate_graph();
        cudaGraph_t graph = nullptr;
        cudaError_t cap_err = cudaStreamBeginCapture(
            g_nm_cuda_scratch.capture_stream, cudaStreamCaptureModeThreadLocal);
        if (cap_err == cudaSuccess) {
            nm_cuda_enqueue_merge_kernels(
                k_pre, k_unit, v_gist, k_norm, mass, true_pos, read_ema, topics,
                dist_mat, row_best, global_best, n_start, target_cap, head_dim,
                params, g_nm_cuda_scratch.capture_stream
            );
            cap_err = cudaStreamEndCapture(g_nm_cuda_scratch.capture_stream, &graph);
            if (cap_err == cudaSuccess && graph != nullptr) {
                cudaGraphExec_t exec = nullptr;
                cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0);
                (void)cudaGraphDestroy(graph);
                if (inst_err == cudaSuccess && exec != nullptr) {
                    g_nm_cuda_scratch.graph_exec = exec;
                    g_nm_cuda_scratch.graph_key = key;
                    g_nm_cuda_scratch.has_graph = true;
                    return cudaGraphLaunch(g_nm_cuda_scratch.graph_exec, stream);
                }
            } else if (graph != nullptr) {
                (void)cudaGraphDestroy(graph);
            }
        }
    }

    nm_cuda_enqueue_merge_kernels(
        k_pre, k_unit, v_gist, k_norm, mass, true_pos, read_ema, topics,
        dist_mat, row_best, global_best, n_start, target_cap, head_dim, params, stream
    );
    return cudaGetLastError();
}

} // extern "C"
