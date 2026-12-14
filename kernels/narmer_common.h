// Shared ROCm/HIP and CUDA device helpers for narmer Tier 1 fixed-frame KV field kernels.
// Copyright (c) 2026 Signalistics (MIT License).

#ifndef NARMER_COMMON_H
#define NARMER_COMMON_H

#include <stdint.h>
#include <math.h>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  #include <hip/hip_runtime.h>
  #define NM_DEVICE __device__ __forceinline__
  #define NM_GLOBAL __global__
  #define NM_WAVE_SIZE warpSize
  #define NM_SHFL_XOR(val, lane_mask) __shfl_xor((val), (lane_mask))
#elif defined(__CUDACC__)
  #include <cuda_runtime.h>
  #define NM_DEVICE __device__ __forceinline__
  #define NM_GLOBAL __global__
  #define NM_WAVE_SIZE 32
  #define NM_SHFL_XOR(val, lane_mask) __shfl_xor_sync(0xffffffffu, (val), (lane_mask))
#else
  #define NM_DEVICE static inline
  #define NM_GLOBAL
  #define NM_WAVE_SIZE 32
#endif

// RoPE layout codes matching Rust `RopeLayout`.
#define NM_ROPE_ROTATE_HALF 0u
#define NM_ROPE_INTERLEAVED 1u

struct NmMergeParams {
    float lambda_mass;
    float lambda_read;
    float lambda_topic;
    float lambda_focus;
    float sharpness_mass_ratio;
    int32_t focus_topic; // -1 if none
};

struct NmPairResult {
    float cost;
    uint32_t i;
    uint32_t j;
};

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

NM_DEVICE float nm_wave_reduce_sum(float v) {
    for (int offset = NM_WAVE_SIZE >> 1; offset > 0; offset >>= 1) {
        v += NM_SHFL_XOR(v, offset);
    }
    return v;
}

NM_DEVICE void nm_apply_rope_pair(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ inv_freq,
    uint32_t k,
    uint32_t half_rotary,
    uint32_t rope_layout,
    float pos
) {
    float angle = pos * inv_freq[k];
    float s, c;
    sincosf(angle, &s, &c);
    if (rope_layout == NM_ROPE_ROTATE_HALF) {
        float lo = src[k];
        float hi = src[k + half_rotary];
        dst[k] = lo * c - hi * s;
        dst[k + half_rotary] = hi * c + lo * s;
    } else {
        uint32_t i0 = 2u * k;
        float x0 = src[i0];
        float x1 = src[i0 + 1u];
        dst[i0] = x0 * c - x1 * s;
        dst[i0 + 1u] = x0 * s + x1 * c;
    }
}

// Kernel 1: Inverse-RoPE a batch of B flushed bridge keys into pre-RoPE well space and compute L2 norm.
// Grid: (batch_count, 1, 1), Block: (min(256, next_pow2(head_dim)), 1, 1)
NM_GLOBAL void nm_inv_rope_bridge(
    const float* __restrict__ k_post_batch, // [B, head_dim]
    const float* __restrict__ stored_pos,   // [B]
    const float* __restrict__ inv_freq,     // [rotary_dim / 2]
    float* __restrict__ k_pre_out,          // [B, head_dim]
    float* __restrict__ k_norm_out,         // [B]
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout
) {
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t half_rot = rotary_dim >> 1;
    const float* src = k_post_batch + (uint64_t)b * head_dim;
    float* dst = k_pre_out + (uint64_t)b * head_dim;
    float neg_pos = -stored_pos[b];

    for (uint32_t k = tid; k < half_rot; k += blockDim.x) {
        nm_apply_rope_pair(src, dst, inv_freq, k, half_rot, rope_layout, neg_pos);
    }
    for (uint32_t d = rotary_dim + tid; d < head_dim; d += blockDim.x) {
        dst[d] = src[d];
    }
    __syncthreads();

    // Compute L2 norm of k_pre via wave + shared reduction.
    float local_sq = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        float x = dst[d];
        local_sq += x * x;
    }
    local_sq = nm_wave_reduce_sum(local_sq);

    __shared__ float s_wave[16];
    uint32_t lane = tid % NM_WAVE_SIZE;
    uint32_t wid = tid / NM_WAVE_SIZE;
    if (lane == 0u) {
        s_wave[wid] = local_sq;
    }
    __syncthreads();

    if (wid == 0u) {
        uint32_t nwaves = (blockDim.x + NM_WAVE_SIZE - 1u) / NM_WAVE_SIZE;
        float v = (lane < nwaves) ? s_wave[lane] : 0.0f;
        v = nm_wave_reduce_sum(v);
        if (lane == 0u) {
            k_norm_out[b] = sqrtf(v);
        }
    }
}

// Kernel 2: Find lowest-cost merge pair (i < j) among N wells for one (layer, kv_head).
// Grid: (N, 1, 1) — block i evaluates all j in (i+1..N) and writes per-row winner to row_best[i].
// A tiny final reduction (or single-block kernel for N <= 512) picks global min.
NM_GLOBAL void nm_pairwise_merge_cost_rows(
    const float* __restrict__ k_pre,     // [N, head_dim]
    const float* __restrict__ k_norm,    // [N]
    const float* __restrict__ mass,      // [N]
    const float* __restrict__ read_ema,  // [N]
    const uint16_t* __restrict__ topics, // [N]
    NmPairResult* __restrict__ row_best, // [N]
    uint32_t n_wells,
    uint32_t head_dim,
    NmMergeParams p
) {
    uint32_t i = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (i >= n_wells) return;

    const float* ki = k_pre + (uint64_t)i * head_dim;
    float norm_i = k_norm[i];
    float mass_i = mass[i];
    float read_i = read_ema[i];
    uint16_t top_i = topics[i];

    float best_cost = 3.402823466e+38f;
    uint32_t best_j = i;

    for (uint32_t j = i + 1u + tid; j < n_wells; j += blockDim.x) {
        const float* kj = k_pre + (uint64_t)j * head_dim;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < head_dim; ++d) {
            dot += ki[d] * kj[d];
        }
        float denom = fmaxf(norm_i * k_norm[j], 1e-8f);
        float cos_sim = fminf(fmaxf(dot / denom, -1.0f), 1.0f);
        float dist = fmaxf(1.0f - cos_sim, 0.0f);

        float mass_f = 1.0f + p.lambda_mass * logf(1.0f + mass_i + mass[j]);
        float read_f = 1.0f + p.lambda_read * (read_i + read_ema[j]);
        float topic_f = (top_i != topics[j]) ? (1.0f + p.lambda_topic) : 1.0f;
        float focus_f = (p.focus_topic >= 0 &&
                         ((int32_t)top_i == p.focus_topic || (int32_t)topics[j] == p.focus_topic))
                            ? (1.0f + p.lambda_focus)
                            : 1.0f;
        float cost = (dist + 1e-5f) * mass_f * read_f * topic_f * focus_f;
        if (cost < best_cost) {
            best_cost = cost;
            best_j = j;
        }
    }

    __shared__ float s_cost[256];
    __shared__ uint32_t s_j[256];
    s_cost[tid] = best_cost;
    s_j[tid] = best_j;
    __syncthreads();

    for (uint32_t stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            if (s_cost[tid + stride] < s_cost[tid]) {
                s_cost[tid] = s_cost[tid + stride];
                s_j[tid] = s_j[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        row_best[i].cost = s_cost[0];
        row_best[i].i = i;
        row_best[i].j = s_j[0];
    }
}

// Kernel 2b: Reduce per-row best pairs `row_best[0..n_wells)` into single `global_best[0]` on GPU.
// Grid: (1, 1, 1), Block: (256, 1, 1)
NM_GLOBAL void nm_reduce_row_best(
    const NmPairResult* __restrict__ row_best, // [n_wells]
    NmPairResult* __restrict__ global_best,    // [1]
    uint32_t n_wells
) {
    uint32_t tid = threadIdx.x;
    float best_cost = 3.402823466e+38f;
    uint32_t best_i = 0u;
    uint32_t best_j = 1u;

    // Last row (n_wells - 1) has no j > i.
    uint32_t limit = (n_wells > 0u) ? (n_wells - 1u) : 0u;
    for (uint32_t idx = tid; idx < limit; idx += blockDim.x) {
        NmPairResult r = row_best[idx];
        if (r.cost < best_cost || (r.cost == best_cost && r.i < best_i)) {
            best_cost = r.cost;
            best_i = r.i;
            best_j = r.j;
        }
    }

    __shared__ float s_cost[256];
    __shared__ uint32_t s_i[256];
    __shared__ uint32_t s_j[256];
    s_cost[tid] = best_cost;
    s_i[tid] = best_i;
    s_j[tid] = best_j;
    __syncthreads();

    for (uint32_t stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            float rc = s_cost[tid + stride];
            if (rc < s_cost[tid] || (rc == s_cost[tid] && s_i[tid + stride] < s_i[tid])) {
                s_cost[tid] = rc;
                s_i[tid] = s_i[tid + stride];
                s_j[tid] = s_j[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        global_best[0].cost = s_cost[0];
        global_best[0].i = s_i[0];
        global_best[0].j = s_j[0];
    }
}

// Kernel 3b: Indirect version of `nm_merge_pair_in_place` reading `(dst_idx, src_idx)` from
// `global_best[0]` so an entire multi-step merge loop runs asynchronously on GPU with zero host sync.
NM_GLOBAL void nm_merge_pair_indirect(
    float* __restrict__ k_pre,
    float* __restrict__ v_gist,
    float* __restrict__ k_norm,
    float* __restrict__ mass,
    double* __restrict__ true_pos,
    float* __restrict__ read_ema,
    uint16_t* __restrict__ topics,
    const NmPairResult* __restrict__ global_best,
    uint32_t last_idx,
    uint32_t head_dim,
    float sharpness_mass_ratio
) {
    uint32_t dst_idx = global_best[0].i;
    uint32_t src_idx = global_best[0].j;
    if (dst_idx >= src_idx || src_idx > last_idx) return;

    uint32_t tid = threadIdx.x;
    float md = mass[dst_idx];
    float ms = mass[src_idx];
    float rd = read_ema[dst_idx];
    float rs = read_ema[src_idx];
    float mt = md + ms;

    bool dst_heavy_src_young = (md >= sharpness_mass_ratio * ms) && (ms <= 2.0f) && (rd < 0.05f);
    bool src_heavy_dst_young = (ms >= sharpness_mass_ratio * md) && (md <= 2.0f) && (rs < 0.05f);

    float* kd = k_pre + (uint64_t)dst_idx * head_dim;
    float* ks = k_pre + (uint64_t)src_idx * head_dim;
    float* vd = v_gist + (uint64_t)dst_idx * head_dim;
    float* vs = v_gist + (uint64_t)src_idx * head_dim;

    float wa = md / mt;
    float wb = ms / mt;
    float local_sq = 0.0f;

    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        float new_k, new_v;
        if (dst_heavy_src_young) {
            new_k = ks[d];
            new_v = vs[d];
        } else if (src_heavy_dst_young) {
            new_k = kd[d];
            new_v = vd[d];
        } else {
            new_k = wa * kd[d] + wb * ks[d];
            new_v = wa * vd[d] + wb * vs[d];
        }
        kd[d] = new_k;
        vd[d] = new_v;
        local_sq += new_k * new_k;
    }
    local_sq = nm_wave_reduce_sum(local_sq);

    __shared__ float s_wave[16];
    uint32_t lane = tid % NM_WAVE_SIZE;
    uint32_t wid = tid / NM_WAVE_SIZE;
    if (lane == 0u) s_wave[wid] = local_sq;
    __syncthreads();

    if (wid == 0u) {
        uint32_t nwaves = (blockDim.x + NM_WAVE_SIZE - 1u) / NM_WAVE_SIZE;
        float v = (lane < nwaves) ? s_wave[lane] : 0.0f;
        v = nm_wave_reduce_sum(v);
        if (lane == 0u) {
            k_norm[dst_idx] = sqrtf(v);
            true_pos[dst_idx] = ((double)md * true_pos[dst_idx] + (double)ms * true_pos[src_idx]) / (double)mt;
            mass[dst_idx] = mt;
            read_ema[dst_idx] = fmaxf(rd, rs);
            if (dst_heavy_src_young || (!src_heavy_dst_young && ms > md)) {
                topics[dst_idx] = topics[src_idx];
            }
        }
    }
    __syncthreads();

    if (src_idx != last_idx) {
        float* kl = k_pre + (uint64_t)last_idx * head_dim;
        float* vl = v_gist + (uint64_t)last_idx * head_dim;
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            ks[d] = kl[d];
            vs[d] = vl[d];
        }
        if (tid == 0u) {
            k_norm[src_idx] = k_norm[last_idx];
            mass[src_idx] = mass[last_idx];
            true_pos[src_idx] = true_pos[last_idx];
            read_ema[src_idx] = read_ema[last_idx];
            topics[src_idx] = topics[last_idx];
        }
    }
}

// Kernel 3: Merge well `src_idx` into `dst_idx` with mass-weighted centroid + sharpness rule,
// then swap-compact `last_idx` into `src_idx`.
// Grid: (1, 1, 1), Block: (min(256, head_dim), 1, 1)
NM_GLOBAL void nm_merge_pair_in_place(
    float* __restrict__ k_pre,     // [cap, head_dim]
    float* __restrict__ v_gist,    // [cap, head_dim]
    float* __restrict__ k_norm,    // [cap]
    float* __restrict__ mass,      // [cap]
    double* __restrict__ true_pos, // [cap]
    float* __restrict__ read_ema,  // [cap]
    uint16_t* __restrict__ topics, // [cap]
    uint32_t dst_idx,
    uint32_t src_idx,
    uint32_t last_idx,
    uint32_t head_dim,
    float sharpness_mass_ratio
) {
    uint32_t tid = threadIdx.x;
    float md = mass[dst_idx];
    float ms = mass[src_idx];
    float rd = read_ema[dst_idx];
    float rs = read_ema[src_idx];
    float mt = md + ms;

    bool dst_heavy_src_young = (md >= sharpness_mass_ratio * ms) && (ms <= 2.0f) && (rd < 0.05f);
    bool src_heavy_dst_young = (ms >= sharpness_mass_ratio * md) && (md <= 2.0f) && (rs < 0.05f);

    float* kd = k_pre + (uint64_t)dst_idx * head_dim;
    float* ks = k_pre + (uint64_t)src_idx * head_dim;
    float* vd = v_gist + (uint64_t)dst_idx * head_dim;
    float* vs = v_gist + (uint64_t)src_idx * head_dim;

    float wa = md / mt;
    float wb = ms / mt;
    float local_sq = 0.0f;

    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        float new_k, new_v;
        if (dst_heavy_src_young) {
            new_k = ks[d];
            new_v = vs[d];
        } else if (src_heavy_dst_young) {
            new_k = kd[d];
            new_v = vd[d];
        } else {
            new_k = wa * kd[d] + wb * ks[d];
            new_v = wa * vd[d] + wb * vs[d];
        }
        kd[d] = new_k;
        vd[d] = new_v;
        local_sq += new_k * new_k;
    }
    local_sq = nm_wave_reduce_sum(local_sq);

    __shared__ float s_wave[16];
    uint32_t lane = tid % NM_WAVE_SIZE;
    uint32_t wid = tid / NM_WAVE_SIZE;
    if (lane == 0u) s_wave[wid] = local_sq;
    __syncthreads();

    if (wid == 0u) {
        uint32_t nwaves = (blockDim.x + NM_WAVE_SIZE - 1u) / NM_WAVE_SIZE;
        float v = (lane < nwaves) ? s_wave[lane] : 0.0f;
        v = nm_wave_reduce_sum(v);
        if (lane == 0u) {
            k_norm[dst_idx] = sqrtf(v);
            true_pos[dst_idx] = ((double)md * true_pos[dst_idx] + (double)ms * true_pos[src_idx]) / (double)mt;
            mass[dst_idx] = mt;
            read_ema[dst_idx] = fmaxf(rd, rs);
            if (dst_heavy_src_young || (!src_heavy_dst_young && ms > md)) {
                topics[dst_idx] = topics[src_idx];
            }
        }
    }
    __syncthreads();

    // Swap-compact last_idx into src_idx if needed.
    if (src_idx != last_idx) {
        float* kl = k_pre + (uint64_t)last_idx * head_dim;
        float* vl = v_gist + (uint64_t)last_idx * head_dim;
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            ks[d] = kl[d];
            vs[d] = vl[d];
        }
        if (tid == 0u) {
            k_norm[src_idx] = k_norm[last_idx];
            mass[src_idx] = mass[last_idx];
            true_pos[src_idx] = true_pos[last_idx];
            read_ema[src_idx] = read_ema[last_idx];
            topics[src_idx] = topics[last_idx];
        }
    }
}

// Kernel 4: Materialize frame keys (forward RoPE or composed shift R(delta)) and log-mass bias.
// Grid: (n_slots, 1, 1), Block: (min(256, head_dim), 1, 1)
NM_GLOBAL void nm_materialize_frame_rope(
    const float* __restrict__ k_src,     // [n_slots, head_dim] (k_pre or k_stored)
    const float* __restrict__ v_src,     // [n_slots, head_dim]
    const float* __restrict__ delta_pos, // [n_slots]: target_pos for k_pre, (target - stored) for window/bridge
    const float* __restrict__ slot_mass, // [n_slots]: M > 1 for gist wells, 1.0 for exact slots
    const float* __restrict__ inv_freq,  // [rotary_dim / 2]
    float* __restrict__ k_frame_out,     // [n_slots, head_dim]
    float* __restrict__ v_frame_out,     // [n_slots, head_dim]
    float* __restrict__ attn_bias_out,   // [n_slots]
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout,
    float mass_bias_alpha
) {
    uint32_t slot = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t half_rot = rotary_dim >> 1;

    const float* ks = k_src + (uint64_t)slot * head_dim;
    const float* vs = v_src + (uint64_t)slot * head_dim;
    float* kd = k_frame_out + (uint64_t)slot * head_dim;
    float* vd = v_frame_out + (uint64_t)slot * head_dim;
    float dpos = delta_pos[slot];

    for (uint32_t k = tid; k < half_rot; k += blockDim.x) {
        nm_apply_rope_pair(ks, kd, inv_freq, k, half_rot, rope_layout, dpos);
    }
    for (uint32_t d = rotary_dim + tid; d < head_dim; d += blockDim.x) {
        kd[d] = ks[d];
    }
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        vd[d] = vs[d];
    }
    if (tid == 0u) {
        float m = slot_mass[slot];
        attn_bias_out[slot] = (m > 1.0f) ? (mass_bias_alpha * logf(m)) : 0.0f;
    }
}

NM_DEVICE float nm_merge_cost_from_dist(
    float dist,
    float mass_i,
    float mass_j,
    float read_i,
    float read_j,
    uint16_t top_i,
    uint16_t top_j,
    const NmMergeParams& p
) {
    float mass_f = 1.0f + p.lambda_mass * __logf(1.0f + mass_i + mass_j);
    float read_f = 1.0f + p.lambda_read * (read_i + read_j);
    float topic_f = (top_i != top_j) ? (1.0f + p.lambda_topic) : 1.0f;
    float focus_f = (p.focus_topic >= 0 &&
                     ((int32_t)top_i == p.focus_topic || (int32_t)top_j == p.focus_topic))
                        ? (1.0f + p.lambda_focus)
                        : 1.0f;
    return (dist + 1e-5f) * mass_f * read_f * topic_f * focus_f;
}

// Kernel 5a: Normalize k_pre[0..n_wells) into unit vectors k_unit[0..n_wells).
// Grid: (n_wells, 1, 1), Block: (min(256, head_dim), 1, 1)
NM_GLOBAL void nm_normalize_k_unit(
    const float* __restrict__ k_pre,
    const float* __restrict__ k_norm,
    float* __restrict__ k_unit,
    uint32_t n_wells,
    uint32_t head_dim
) {
    uint32_t i = blockIdx.x;
    if (i >= n_wells) return;
    float norm = k_norm[i];
    float inv = (norm > 1e-8f) ? (1.0f / norm) : 0.0f;
    const float* src = k_pre + (uint64_t)i * head_dim;
    float* dst = k_unit + (uint64_t)i * head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = src[d] * inv;
    }
}

// Kernel 5b: Build symmetric pairwise cosine-distance matrix and initial row_best[0..n_wells).
// Coalesced wave32 dot products with shared k_unit[i].
// Grid: (n_wells, 1, 1), Block: (256, 1, 1) (8 waves of 32 threads)
NM_GLOBAL void nm_init_dist_and_row_best(
    const float* __restrict__ k_unit,
    const float* __restrict__ mass,
    const float* __restrict__ read_ema,
    const uint16_t* __restrict__ topics,
    float* __restrict__ dist_mat,
    NmPairResult* __restrict__ row_best,
    uint32_t n_wells,
    uint32_t stride,
    uint32_t head_dim,
    NmMergeParams p
) {
    uint32_t i = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (i >= n_wells) return;

    __shared__ float s_ki[512];
    const float* ki_glb = k_unit + (uint64_t)i * head_dim;
    bool use_smem = (head_dim <= 512u);
    if (use_smem) {
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            s_ki[d] = ki_glb[d];
        }
    }
    if (tid == 0u) {
        dist_mat[(uint64_t)i * stride + i] = 0.0f;
    }
    __syncthreads();

    float mass_i = mass[i];
    float read_i = read_ema[i];
    uint16_t top_i = topics[i];

    uint32_t lane = tid % NM_WAVE_SIZE;
    uint32_t wid = tid / NM_WAVE_SIZE;
    uint32_t nwaves = blockDim.x / NM_WAVE_SIZE;

    float best_cost = 3.402823466e+38f;
    uint32_t best_j = i;

    for (uint32_t j = i + 1u + wid; j < n_wells; j += nwaves) {
        const float* kj = k_unit + (uint64_t)j * head_dim;
        float dot = 0.0f;
        if (use_smem && ((head_dim & 3u) == 0u)) {
            uint32_t d4 = head_dim >> 2;
            const float4* ki4 = reinterpret_cast<const float4*>(s_ki);
            const float4* kj4 = reinterpret_cast<const float4*>(kj);
            for (uint32_t d = lane; d < d4; d += NM_WAVE_SIZE) {
                float4 a = ki4[d];
                float4 b = kj4[d];
                dot += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        } else if (use_smem) {
            for (uint32_t d = lane; d < head_dim; d += NM_WAVE_SIZE) {
                dot += s_ki[d] * kj[d];
            }
        } else {
            for (uint32_t d = lane; d < head_dim; d += NM_WAVE_SIZE) {
                dot += ki_glb[d] * kj[d];
            }
        }
        dot = nm_wave_reduce_sum(dot);
        if (lane == 0u) {
            float cos_sim = fminf(fmaxf(dot, -1.0f), 1.0f);
            float dist = fmaxf(1.0f - cos_sim, 0.0f);
            dist_mat[(uint64_t)i * stride + j] = dist;
            dist_mat[(uint64_t)j * stride + i] = dist;
            float cost = nm_merge_cost_from_dist(
                dist, mass_i, mass[j], read_i, read_ema[j], top_i, topics[j], p);
            if (cost < best_cost || (cost == best_cost && j < best_j)) {
                best_cost = cost;
                best_j = j;
            }
        }
    }

    __shared__ float s_wcost[16];
    __shared__ uint32_t s_wj[16];
    if (lane == 0u) {
        s_wcost[wid] = best_cost;
        s_wj[wid] = best_j;
    }
    __syncthreads();

    if (tid == 0u) {
        float fc = 3.402823466e+38f;
        uint32_t fj = i;
        for (uint32_t w = 0u; w < nwaves; ++w) {
            float wc = s_wcost[w];
            if (wc < fc || (wc == fc && s_wj[w] < fj)) {
                fc = wc;
                fj = s_wj[w];
            }
        }
        row_best[i].cost = fc;
        row_best[i].i = i;
        row_best[i].j = fj;
    }
}

// Kernel 5c: Fused global min reduction + in-place merge + k_unit update + swap-compact.
// Grid: (1, 1, 1), Block: (256, 1, 1)
NM_GLOBAL void nm_reduce_and_merge_step(
    float* __restrict__ k_pre,
    float* __restrict__ k_unit,
    float* __restrict__ v_gist,
    float* __restrict__ k_norm,
    float* __restrict__ mass,
    double* __restrict__ true_pos,
    float* __restrict__ read_ema,
    uint16_t* __restrict__ topics,
    const NmPairResult* __restrict__ row_best,
    NmPairResult* __restrict__ global_best,
    uint32_t n_wells,
    uint32_t head_dim,
    float sharpness_mass_ratio
) {
    uint32_t tid = threadIdx.x;
    float best_cost = 3.402823466e+38f;
    uint32_t best_i = 0u;
    uint32_t best_j = 1u;

    uint32_t limit = (n_wells > 0u) ? (n_wells - 1u) : 0u;
    for (uint32_t idx = tid; idx < limit; idx += blockDim.x) {
        NmPairResult r = row_best[idx];
        if (r.cost < best_cost || (r.cost == best_cost && r.i < best_i)) {
            best_cost = r.cost;
            best_i = r.i;
            best_j = r.j;
        }
    }

    __shared__ float s_cost[256];
    __shared__ uint32_t s_i[256];
    __shared__ uint32_t s_j[256];
    s_cost[tid] = best_cost;
    s_i[tid] = best_i;
    s_j[tid] = best_j;
    __syncthreads();

    for (uint32_t stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            float rc = s_cost[tid + stride];
            if (rc < s_cost[tid] || (rc == s_cost[tid] && s_i[tid + stride] < s_i[tid])) {
                s_cost[tid] = rc;
                s_i[tid] = s_i[tid + stride];
                s_j[tid] = s_j[tid + stride];
            }
        }
        __syncthreads();
    }

    uint32_t dst_idx = s_i[0];
    uint32_t src_idx = s_j[0];
    uint32_t last_idx = n_wells - 1u;
    if (tid == 0u) {
        global_best[0].cost = s_cost[0];
        global_best[0].i = dst_idx;
        global_best[0].j = src_idx;
    }
    if (dst_idx >= src_idx || src_idx > last_idx) return;

    float md = mass[dst_idx];
    float ms = mass[src_idx];
    float rd = read_ema[dst_idx];
    float rs = read_ema[src_idx];
    float mt = md + ms;

    bool dst_heavy_src_young = (md >= sharpness_mass_ratio * ms) && (ms <= 2.0f) && (rd < 0.05f);
    bool src_heavy_dst_young = (ms >= sharpness_mass_ratio * md) && (md <= 2.0f) && (rs < 0.05f);

    float* kd = k_pre + (uint64_t)dst_idx * head_dim;
    float* ks = k_pre + (uint64_t)src_idx * head_dim;
    float* vd = v_gist + (uint64_t)dst_idx * head_dim;
    float* vs = v_gist + (uint64_t)src_idx * head_dim;

    float wa = md / mt;
    float wb = ms / mt;
    float local_sq = 0.0f;

    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        float new_k, new_v;
        if (dst_heavy_src_young) {
            new_k = ks[d];
            new_v = vs[d];
        } else if (src_heavy_dst_young) {
            new_k = kd[d];
            new_v = vd[d];
        } else {
            new_k = wa * kd[d] + wb * ks[d];
            new_v = wa * vd[d] + wb * vs[d];
        }
        kd[d] = new_k;
        vd[d] = new_v;
        local_sq += new_k * new_k;
    }
    local_sq = nm_wave_reduce_sum(local_sq);

    __shared__ float s_wave[16];
    __shared__ float s_inv_norm;
    uint32_t lane = tid % NM_WAVE_SIZE;
    uint32_t wid = tid / NM_WAVE_SIZE;
    if (lane == 0u) s_wave[wid] = local_sq;
    __syncthreads();

    if (wid == 0u) {
        uint32_t nwaves = (blockDim.x + NM_WAVE_SIZE - 1u) / NM_WAVE_SIZE;
        float v = (lane < nwaves) ? s_wave[lane] : 0.0f;
        v = nm_wave_reduce_sum(v);
        if (lane == 0u) {
            float new_norm = sqrtf(v);
            k_norm[dst_idx] = new_norm;
            s_inv_norm = (new_norm > 1e-8f) ? (1.0f / new_norm) : 0.0f;
            true_pos[dst_idx] = ((double)md * true_pos[dst_idx] + (double)ms * true_pos[src_idx]) / (double)mt;
            mass[dst_idx] = mt;
            read_ema[dst_idx] = fmaxf(rd, rs);
            if (dst_heavy_src_young || (!src_heavy_dst_young && ms > md)) {
                topics[dst_idx] = topics[src_idx];
            }
        }
    }
    __syncthreads();

    float inv_norm = s_inv_norm;
    float* kud = k_unit + (uint64_t)dst_idx * head_dim;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        kud[d] = kd[d] * inv_norm;
    }

    if (src_idx != last_idx) {
        float* kl = k_pre + (uint64_t)last_idx * head_dim;
        float* kul = k_unit + (uint64_t)last_idx * head_dim;
        float* kus = k_unit + (uint64_t)src_idx * head_dim;
        float* vl = v_gist + (uint64_t)last_idx * head_dim;
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            ks[d] = kl[d];
            kus[d] = kul[d];
            vs[d] = vl[d];
        }
        if (tid == 0u) {
            k_norm[src_idx] = k_norm[last_idx];
            mass[src_idx] = mass[last_idx];
            true_pos[src_idx] = true_pos[last_idx];
            read_ema[src_idx] = read_ema[last_idx];
            topics[src_idx] = topics[last_idx];
        }
    }
}

// Kernel 5d: Incrementally update 1 row/col (`dst_idx`) and swap-copy `last_idx -> src_idx` in `dist_mat`.
// Grid: ((new_n + 7) / 8, 1, 1), Block: (256, 1, 1) (1 wave per column j < new_n)
NM_GLOBAL void nm_update_dist_after_merge(
    const float* __restrict__ k_unit,
    const NmPairResult* __restrict__ global_best,
    float* __restrict__ dist_mat,
    uint32_t new_n,
    uint32_t stride,
    uint32_t head_dim
) {
    uint32_t lane = threadIdx.x % NM_WAVE_SIZE;
    uint32_t wid = threadIdx.x / NM_WAVE_SIZE;
    uint32_t nwaves = blockDim.x / NM_WAVE_SIZE;
    uint32_t j = blockIdx.x * nwaves + wid;
    if (j >= new_n) return;

    uint32_t dst_idx = global_best[0].i;
    uint32_t src_idx = global_best[0].j;
    uint32_t last_idx = new_n;

    if (j == dst_idx) {
        if (lane == 0u) {
            dist_mat[(uint64_t)dst_idx * stride + dst_idx] = 0.0f;
            if (src_idx < new_n) {
                dist_mat[(uint64_t)src_idx * stride + src_idx] = 0.0f;
            }
        }
        return;
    }

    // Swap-copy `last_idx -> src_idx` before updating `dst_idx` (reads row `last_idx` which is immutable).
    if (src_idx < new_n && j != src_idx && lane == 0u) {
        float d_sw = dist_mat[(uint64_t)last_idx * stride + j];
        dist_mat[(uint64_t)src_idx * stride + j] = d_sw;
        dist_mat[(uint64_t)j * stride + src_idx] = d_sw;
    }

    const float* kd = k_unit + (uint64_t)dst_idx * head_dim;
    const float* kj = k_unit + (uint64_t)j * head_dim;
    float dot = 0.0f;
    if ((head_dim & 3u) == 0u) {
        uint32_t d4 = head_dim >> 2;
        const float4* kd4 = reinterpret_cast<const float4*>(kd);
        const float4* kj4 = reinterpret_cast<const float4*>(kj);
        for (uint32_t d = lane; d < d4; d += NM_WAVE_SIZE) {
            float4 a = kd4[d];
            float4 b = kj4[d];
            dot += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (uint32_t d = lane; d < head_dim; d += NM_WAVE_SIZE) {
            dot += kd[d] * kj[d];
        }
    }
    dot = nm_wave_reduce_sum(dot);
    if (lane == 0u) {
        float cos_sim = fminf(fmaxf(dot, -1.0f), 1.0f);
        float dist = fmaxf(1.0f - cos_sim, 0.0f);
        dist_mat[(uint64_t)dst_idx * stride + j] = dist;
        dist_mat[(uint64_t)j * stride + dst_idx] = dist;
    }
}

// Kernel 5e: Incrementally update `row_best[0..new_n)` after a merge.
// 1 wave (32 threads) per row: zero shared memory, zero __syncthreads(), pure wave shuffle reduction.
// Grid: (new_n, 1, 1), Block: (32, 1, 1)
NM_GLOBAL void nm_update_row_best_after_merge(
    const float* __restrict__ dist_mat,
    const float* __restrict__ mass,
    const float* __restrict__ read_ema,
    const uint16_t* __restrict__ topics,
    const NmPairResult* __restrict__ global_best,
    NmPairResult* __restrict__ row_best,
    uint32_t new_n,
    uint32_t stride,
    NmMergeParams p
) {
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (r >= new_n) return;

    if (r + 1u >= new_n) {
        if (tid == 0u) {
            row_best[r].cost = 3.402823466e+38f;
            row_best[r].i = r;
            row_best[r].j = r;
        }
        return;
    }

    uint32_t dst_idx = global_best[0].i;
    uint32_t src_idx = global_best[0].j;
    uint32_t last_idx = new_n;
    NmPairResult prev = row_best[r];
    bool need_rescan = (r == dst_idx) || (r == src_idx) ||
                       (prev.j == dst_idx) || (prev.j == src_idx) || (prev.j == last_idx);

    float mass_r = mass[r];
    float read_r = read_ema[r];
    uint16_t top_r = topics[r];
    const float* drow = dist_mat + (uint64_t)r * stride;

    if (!need_rescan) {
        if (tid == 0u) {
            float bc = prev.cost;
            uint32_t bj = prev.j;
            if (dst_idx > r) {
                float c = nm_merge_cost_from_dist(
                    drow[dst_idx], mass_r, mass[dst_idx], read_r, read_ema[dst_idx], top_r, topics[dst_idx], p);
                if (c < bc || (c == bc && dst_idx < bj)) {
                    bc = c;
                    bj = dst_idx;
                }
            }
            if (src_idx < new_n && src_idx > r) {
                float c = nm_merge_cost_from_dist(
                    drow[src_idx], mass_r, mass[src_idx], read_r, read_ema[src_idx], top_r, topics[src_idx], p);
                if (c < bc || (c == bc && src_idx < bj)) {
                    bc = c;
                    bj = src_idx;
                }
            }
            row_best[r].cost = bc;
            row_best[r].i = r;
            row_best[r].j = bj;
        }
        return;
    }

    float best_cost = 3.402823466e+38f;
    uint32_t best_j = r + 1u;
    for (uint32_t j = r + 1u + tid; j < new_n; j += NM_WAVE_SIZE) {
        float c = nm_merge_cost_from_dist(
            drow[j], mass_r, mass[j], read_r, read_ema[j], top_r, topics[j], p);
        if (c < best_cost || (c == best_cost && j < best_j)) {
            best_cost = c;
            best_j = j;
        }
    }

    for (int offset = NM_WAVE_SIZE >> 1; offset > 0; offset >>= 1) {
        float oc = NM_SHFL_XOR(best_cost, offset);
        uint32_t oj = NM_SHFL_XOR(best_j, offset);
        if (oc < best_cost || (oc == best_cost && oj < best_j)) {
            best_cost = oc;
            best_j = oj;
        }
    }
    if (tid == 0u) {
        row_best[r].cost = best_cost;
        row_best[r].i = r;
        row_best[r].j = best_j;
    }
}

#endif // device
#endif // NARMER_COMMON_H
