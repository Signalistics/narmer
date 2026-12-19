// ROCm/HIP entry translation unit for narmer GPU kernels (gfx11 / gfx12 RDNA4).
// Compile with: hipcc --offload-arch=gfx1201 -O3 -shared -fPIC narmer_field.hip -o libnarmer_hip.so
// Or JIT via hiprtc using NARMER_COMMON_H + NARMER_HIP_SRC.
// Copyright (c) 2026 Signalistics (MITNC-1.0 / LicenseRef-MITNC-1.0; see LICENSE).

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include "narmer_common.h"

#include <string.h>
#if !defined(__HIPCC_RTC__)
#include <mutex>
#endif

namespace {
struct NmHipGraphKey {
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

struct NmHipScratch {
    float* k_unit = nullptr;
    size_t k_unit_elems = 0;
    float* dist_mat = nullptr;
    size_t dist_elems = 0;
    hipStream_t capture_stream = nullptr;
    hipGraphExec_t graph_exec = nullptr;
    NmHipGraphKey graph_key = {};
    bool has_graph = false;
};

static constexpr int NM_HIP_MAX_DEVICES = 16;
static NmHipScratch g_nm_hip_scratch[NM_HIP_MAX_DEVICES];
#if !defined(__HIPCC_RTC__)
static std::mutex g_nm_hip_scratch_mu;
#endif

static NmHipScratch* nm_hip_current_scratch() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= NM_HIP_MAX_DEVICES) {
        dev = 0;
    }
    return &g_nm_hip_scratch[dev];
}

static void nm_hip_invalidate_graph(NmHipScratch* sc) {
    if (sc->has_graph && sc->graph_exec) {
        (void)hipGraphExecDestroy(sc->graph_exec);
    }
    sc->graph_exec = nullptr;
    sc->has_graph = false;
}

static hipError_t nm_hip_ensure_scratch(NmHipScratch* sc, size_t k_elems, size_t d_elems) {
    if (k_elems > sc->k_unit_elems) {
        if (sc->k_unit || sc->has_graph) {
            (void)hipDeviceSynchronize();
        }
        nm_hip_invalidate_graph(sc);
        if (sc->k_unit) (void)hipFree(sc->k_unit);
        sc->k_unit = nullptr;
        sc->k_unit_elems = 0;
        hipError_t err = hipMalloc(&sc->k_unit, k_elems * sizeof(float));
        if (err != hipSuccess) return err;
        sc->k_unit_elems = k_elems;
    }
    if (d_elems > sc->dist_elems) {
        if (sc->dist_mat || sc->has_graph) {
            (void)hipDeviceSynchronize();
        }
        nm_hip_invalidate_graph(sc);
        if (sc->dist_mat) (void)hipFree(sc->dist_mat);
        sc->dist_mat = nullptr;
        sc->dist_elems = 0;
        hipError_t err = hipMalloc(&sc->dist_mat, d_elems * sizeof(float));
        if (err != hipSuccess) return err;
        sc->dist_elems = d_elems;
    }
    return hipSuccess;
}

static uint32_t nm_hip_norm_threads(uint32_t head_dim) {
    uint32_t work = ((head_dim & 3u) == 0u) ? (head_dim >> 2) : head_dim;
    if (work <= 64u) return 64u;
    if (work <= 128u) return 128u;
    return 256u;
}

static void nm_hip_enqueue_merge_fused_batched(
    float* k_pre,
    float* v_gist,
    float* k_norm,
    float* mass,
    double* true_pos,
    float* read_ema,
    uint16_t* topics,
    float* sim_mat,
    NmPairResult* row_best,
    NmPairResult* global_best,
    uint32_t num_heads,
    uint32_t n_start,
    uint32_t target_cap,
    uint32_t head_dim,
    NmMergeParams params,
    hipStream_t s
) {
    if ((head_dim & 15u) == 0u) {
        uint32_t num_tiles = (n_start + 63u) / 64u;
        uint32_t tri_tiles = num_tiles * (num_tiles + 1u) / 2u;
        hipLaunchKernelGGL(
            nm_init_sim_tiled64_batched,
            dim3(tri_tiles, num_heads, 1),
            dim3(256u, 1, 1),
            0,
            s,
            k_pre,
            k_norm,
            sim_mat,
            n_start,
            n_start,
            head_dim,
            num_tiles
        );
    } else {
        hipLaunchKernelGGL(
            nm_init_sim_generic_batched,
            dim3(n_start, num_heads, 1),
            dim3(256u, 1, 1),
            0,
            s,
            k_pre,
            k_norm,
            sim_mat,
            n_start,
            n_start,
            head_dim
        );
    }
    uint32_t merge_threads = (n_start <= 128u) ? 256u : 512u;
    hipLaunchKernelGGL(
        nm_merge_loop_fused,
        dim3(num_heads, 1, 1),
        dim3(merge_threads, 1, 1),
        0,
        s,
        k_pre,
        v_gist,
        k_norm,
        mass,
        true_pos,
        read_ema,
        topics,
        sim_mat,
        row_best,
        global_best,
        n_start,
        target_cap,
        head_dim,
        params
    );
}

static void nm_hip_enqueue_merge_kernels(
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
    hipStream_t s
) {
    uint32_t norm_threads = nm_hip_norm_threads(head_dim);
    hipLaunchKernelGGL(
        nm_normalize_k_unit,
        dim3(n_start, 1, 1),
        dim3(norm_threads, 1, 1),
        0,
        s,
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
        s,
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
            s,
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
            s,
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
            dim3(32u, 1, 1),
            0,
            s,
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
    float mass_bias_max,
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
        mass_bias_alpha,
        mass_bias_max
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
#if !defined(__HIPCC_RTC__)
    std::lock_guard<std::mutex> scratch_lock(g_nm_hip_scratch_mu);
#endif
    NmHipScratch* sc = nm_hip_current_scratch();
    size_t d_elems = (size_t)n_start * n_start;

    // Fast path: 2-kernel launch (fused-norm tiled Gram init + single persistent-workgroup
    // bilinear-Gram merge loop). Zero k_unit scratch and zero O(B) dispatch barriers.
    if (n_start <= NM_FUSED_MAX_WELLS) {
        hipError_t err = nm_hip_ensure_scratch(sc, 0u, d_elems);
        if (err != hipSuccess) return err;
        nm_hip_enqueue_merge_fused_batched(
            k_pre, v_gist, k_norm, mass, true_pos, read_ema, topics,
            sc->dist_mat, row_best, global_best, 1u, n_start, target_cap, head_dim,
            params, stream
        );
        return hipGetLastError();
    }

    size_t k_elems = (size_t)n_start * head_dim;
    hipError_t err = nm_hip_ensure_scratch(sc, k_elems, d_elems);
    if (err != hipSuccess) return err;

    float* k_unit = sc->k_unit;
    float* dist_mat = sc->dist_mat;

    NmHipGraphKey key;
    memset(&key, 0, sizeof(key));
    key.k_pre = k_pre;
    key.v_gist = v_gist;
    key.k_norm = k_norm;
    key.mass = mass;
    key.true_pos = true_pos;
    key.read_ema = read_ema;
    key.topics = topics;
    key.row_best = row_best;
    key.global_best = global_best;
    key.k_unit = k_unit;
    key.dist_mat = dist_mat;
    key.n_start = n_start;
    key.target_cap = target_cap;
    key.head_dim = head_dim;
    key.params = params;

    if (sc->has_graph &&
        memcmp(&sc->graph_key, &key, sizeof(NmHipGraphKey)) == 0) {
        return hipGraphLaunch(sc->graph_exec, stream);
    }

    // Capture a reusable HIP graph on a non-blocking capture stream so repeat calls
    // replay all merge steps in a single hardware submission without dispatch stalls.
    if (!sc->capture_stream) {
        (void)hipStreamCreateWithFlags(&sc->capture_stream, hipStreamNonBlocking);
    }
    if (sc->capture_stream) {
        nm_hip_invalidate_graph(sc);
        hipGraph_t graph = nullptr;
        hipError_t cap_err = hipStreamBeginCapture(
            sc->capture_stream, hipStreamCaptureModeThreadLocal);
        if (cap_err == hipSuccess) {
            nm_hip_enqueue_merge_kernels(
                k_pre, k_unit, v_gist, k_norm, mass, true_pos, read_ema, topics,
                dist_mat, row_best, global_best, n_start, target_cap, head_dim,
                params, sc->capture_stream
            );
            cap_err = hipStreamEndCapture(sc->capture_stream, &graph);
            if (cap_err == hipSuccess && graph != nullptr) {
                hipGraphExec_t exec = nullptr;
                hipError_t inst_err = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                (void)hipGraphDestroy(graph);
                if (inst_err == hipSuccess && exec != nullptr) {
                    sc->graph_exec = exec;
                    sc->graph_key = key;
                    sc->has_graph = true;
                    return hipGraphLaunch(sc->graph_exec, stream);
                }
            } else if (graph != nullptr) {
                (void)hipGraphDestroy(graph);
            }
        }
    }

    nm_hip_enqueue_merge_kernels(
        k_pre, k_unit, v_gist, k_norm, mass, true_pos, read_ema, topics,
        dist_mat, row_best, global_best, n_start, target_cap, head_dim, params, stream
    );
    return hipGetLastError();
}

hipError_t nm_hip_launch_inv_rope_bridge_batched(
    const float* k_post_batch,
    const float* stored_pos,
    const float* inv_freq,
    float* k_pre_out,
    float* k_norm_out,
    uint32_t num_heads,
    uint32_t batch_count,
    uint32_t pos_stride,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout,
    hipStream_t stream
) {
    if (num_heads == 0u || batch_count == 0u) return hipSuccess;
    uint32_t threads = (head_dim < 256u) ? ((head_dim < 64u) ? 64u : 128u) : 256u;
    hipLaunchKernelGGL(
        nm_inv_rope_bridge_batched,
        dim3(batch_count, num_heads, 1),
        dim3(threads, 1, 1),
        0,
        stream,
        k_post_batch,
        stored_pos,
        inv_freq,
        k_pre_out,
        k_norm_out,
        batch_count,
        pos_stride,
        head_dim,
        rotary_dim,
        rope_layout
    );
    return hipGetLastError();
}

hipError_t nm_hip_launch_materialize_frame_batched(
    const float* k_src,
    const float* v_src,
    const float* delta_pos,
    const float* slot_mass,
    const float* inv_freq,
    float* k_frame_out,
    float* v_frame_out,
    float* attn_bias_out,
    uint32_t num_heads,
    uint32_t n_slots,
    uint32_t delta_stride,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout,
    float mass_bias_alpha,
    float mass_bias_max,
    hipStream_t stream
) {
    if (num_heads == 0u || n_slots == 0u) return hipSuccess;
    uint32_t threads = (head_dim < 256u) ? ((head_dim < 64u) ? 64u : 128u) : 256u;
    hipLaunchKernelGGL(
        nm_materialize_frame_rope_batched,
        dim3(n_slots, num_heads, 1),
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
        n_slots,
        delta_stride,
        head_dim,
        rotary_dim,
        rope_layout,
        mass_bias_alpha,
        mass_bias_max
    );
    return hipGetLastError();
}

hipError_t nm_hip_launch_merge_to_budget_batched(
    float* k_pre,
    float* v_gist,
    float* k_norm,
    float* mass,
    double* true_pos,
    float* read_ema,
    uint16_t* topics,
    NmPairResult* row_best,
    NmPairResult* global_best,
    uint32_t num_heads,
    uint32_t n_start,
    uint32_t target_cap,
    uint32_t head_dim,
    NmMergeParams params,
    hipStream_t stream
) {
    if (num_heads == 0u || n_start <= target_cap) return hipSuccess;
    if (n_start <= NM_FUSED_MAX_WELLS) {
#if !defined(__HIPCC_RTC__)
        std::lock_guard<std::mutex> scratch_lock(g_nm_hip_scratch_mu);
#endif
        NmHipScratch* sc = nm_hip_current_scratch();
        size_t d_elems = (size_t)num_heads * n_start * n_start;
        hipError_t err = nm_hip_ensure_scratch(sc, 0u, d_elems);
        if (err != hipSuccess) return err;

        nm_hip_enqueue_merge_fused_batched(
            k_pre, v_gist, k_norm, mass, true_pos, read_ema, topics,
            sc->dist_mat, row_best, global_best,
            num_heads, n_start, target_cap, head_dim, params, stream
        );
        return hipGetLastError();
    }

    // Fallback for n_start > NM_FUSED_MAX_WELLS: run each head sequentially via multi-kernel path.
    for (uint32_t h = 0u; h < num_heads; ++h) {
        size_t vec_off = (size_t)h * n_start * head_dim;
        size_t sc_off = (size_t)h * n_start;
        hipError_t err = nm_hip_launch_merge_to_budget(
            k_pre + vec_off,
            v_gist + vec_off,
            k_norm + sc_off,
            mass + sc_off,
            true_pos + sc_off,
            read_ema + sc_off,
            topics + sc_off,
            row_best + sc_off,
            global_best + h,
            n_start,
            target_cap,
            head_dim,
            params,
            stream
        );
        if (err != hipSuccess) return err;
    }
    return hipSuccess;
}

hipError_t nm_hip_launch_dense_score_batch(
    const float* queries,
    const float* docs,
    float* scores_out,
    uint32_t num_queries,
    uint32_t num_docs,
    uint32_t dim,
    hipStream_t stream
) {
    if (num_queries == 0u || num_docs == 0u || dim == 0u) return hipSuccess;
    hipLaunchKernelGGL(
        nm_dense_score_batch,
        dim3(num_docs, num_queries, 1),
        dim3(128u, 1, 1),
        0,
        stream,
        queries,
        docs,
        scores_out,
        num_queries,
        num_docs,
        dim
    );
    return hipGetLastError();
}

static uint32_t nm_hip_head_threads(uint32_t head_dim) {
    if (head_dim <= 64u) return 64u;
    if (head_dim <= 128u) return 128u;
    return 256u;
}

hipError_t nm_hip_launch_ingest_kv_cache_batched(
    const void* const* layer_k_ptrs,
    const void* const* layer_v_ptrs,
    const float* stored_pos_arr,
    const float* inv_freq,
    float* k_pre_wells,
    float* v_wells,
    float* k_norm_wells,
    float* mass_wells,
    double* true_pos_wells,
    float* read_ema_wells,
    uint16_t* topic_wells,
    uint32_t num_global_layers,
    uint32_t num_kv_heads,
    uint64_t kv_slot_stride,
    uint64_t kv_head_stride,
    uint32_t kv_dtype,
    uint32_t src_slot_start,
    uint32_t count,
    float stored_pos_start,
    uint64_t true_pos_start,
    uint32_t well_stride,
    uint32_t dst_well_offset,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout,
    hipStream_t stream
) {
    uint32_t num_heads = num_global_layers * num_kv_heads;
    if (num_heads == 0u || count == 0u) return hipSuccess;
    uint32_t threads = nm_hip_head_threads(head_dim);
    hipLaunchKernelGGL(
        nm_ingest_kv_cache_batched,
        dim3(count, num_heads, 1),
        dim3(threads, 1, 1),
        0,
        stream,
        layer_k_ptrs,
        layer_v_ptrs,
        stored_pos_arr,
        inv_freq,
        k_pre_wells,
        v_wells,
        k_norm_wells,
        mass_wells,
        true_pos_wells,
        read_ema_wells,
        topic_wells,
        num_kv_heads,
        kv_slot_stride,
        kv_head_stride,
        kv_dtype,
        src_slot_start,
        count,
        stored_pos_start,
        true_pos_start,
        well_stride,
        dst_well_offset,
        head_dim,
        rotary_dim,
        rope_layout
    );
    return hipGetLastError();
}

hipError_t nm_hip_launch_materialize_wells_to_kv_cache_batched(
    const float* k_pre_wells,
    const float* v_wells,
    const float* mass_wells,
    const float* delta_pos,
    const float* inv_freq,
    void* const* layer_k_ptrs,
    void* const* layer_v_ptrs,
    float* attn_bias_out,
    uint32_t num_global_layers,
    uint32_t num_kv_heads,
    uint64_t kv_slot_stride,
    uint64_t kv_head_stride,
    uint32_t kv_dtype,
    uint32_t well_stride,
    uint32_t src_well_offset,
    uint32_t dst_slot_start,
    uint32_t n_slots,
    uint32_t bias_stride,
    float dst_pos_start,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout,
    float mass_bias_alpha,
    float mass_bias_max,
    hipStream_t stream
) {
    uint32_t num_heads = num_global_layers * num_kv_heads;
    if (num_heads == 0u || n_slots == 0u) return hipSuccess;
    uint32_t threads = nm_hip_head_threads(head_dim);
    hipLaunchKernelGGL(
        nm_materialize_wells_to_kv_cache_batched,
        dim3(n_slots, num_heads, 1),
        dim3(threads, 1, 1),
        0,
        stream,
        k_pre_wells,
        v_wells,
        mass_wells,
        delta_pos,
        inv_freq,
        layer_k_ptrs,
        layer_v_ptrs,
        attn_bias_out,
        num_kv_heads,
        kv_slot_stride,
        kv_head_stride,
        kv_dtype,
        well_stride,
        src_well_offset,
        dst_slot_start,
        n_slots,
        bias_stride,
        dst_pos_start,
        head_dim,
        rotary_dim,
        rope_layout,
        mass_bias_alpha,
        mass_bias_max
    );
    return hipGetLastError();
}

hipError_t nm_hip_launch_shift_kv_cache_batched(
    const void* const* src_k_ptrs,
    const void* const* src_v_ptrs,
    void* const* dst_k_ptrs,
    void* const* dst_v_ptrs,
    const float* inv_freq,
    uint32_t num_global_layers,
    uint32_t num_kv_heads,
    uint64_t src_slot_stride,
    uint64_t src_head_stride,
    uint32_t src_dtype,
    uint32_t src_slot_start,
    uint64_t dst_slot_stride,
    uint64_t dst_head_stride,
    uint32_t dst_dtype,
    uint32_t dst_slot_start,
    uint32_t count,
    float delta_pos,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout,
    hipStream_t stream
) {
    uint32_t num_heads = num_global_layers * num_kv_heads;
    if (num_heads == 0u || count == 0u) return hipSuccess;
    uint32_t threads = nm_hip_head_threads(head_dim);
    hipLaunchKernelGGL(
        nm_shift_kv_cache_batched,
        dim3(count, num_heads, 1),
        dim3(threads, 1, 1),
        0,
        stream,
        src_k_ptrs,
        src_v_ptrs,
        dst_k_ptrs,
        dst_v_ptrs,
        inv_freq,
        num_kv_heads,
        src_slot_stride,
        src_head_stride,
        src_dtype,
        src_slot_start,
        dst_slot_stride,
        dst_head_stride,
        dst_dtype,
        dst_slot_start,
        count,
        delta_pos,
        head_dim,
        rotary_dim,
        rope_layout
    );
    return hipGetLastError();
}

hipError_t nm_hip_launch_repack_wells_batched(
    const float* src_k,
    const float* src_v,
    const float* src_kn,
    const float* src_m,
    const double* src_tp,
    const float* src_r,
    const uint16_t* src_t,
    float* dst_k,
    float* dst_v,
    float* dst_kn,
    float* dst_m,
    double* dst_tp,
    float* dst_r,
    uint16_t* dst_t,
    uint32_t num_heads,
    uint32_t src_stride,
    uint32_t dst_stride,
    uint32_t count,
    uint32_t head_dim,
    hipStream_t stream
) {
    if (num_heads == 0u || count == 0u) return hipSuccess;
    uint32_t threads = nm_hip_head_threads(head_dim);
    hipLaunchKernelGGL(
        nm_repack_wells_batched,
        dim3(count, num_heads, 1),
        dim3(threads, 1, 1),
        0,
        stream,
        src_k,
        src_v,
        src_kn,
        src_m,
        src_tp,
        src_r,
        src_t,
        dst_k,
        dst_v,
        dst_kn,
        dst_m,
        dst_tp,
        dst_r,
        dst_t,
        src_stride,
        dst_stride,
        count,
        head_dim
    );
    return hipGetLastError();
}

} // extern "C"
