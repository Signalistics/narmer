// Shared ROCm/HIP and CUDA device helpers for narmer Tier 1 fixed-frame KV field kernels.
// Copyright (c) 2026 Signalistics (MITNC-1.0 / LicenseRef-MITNC-1.0; see LICENSE).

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
  #define NM_BALLOT32(pred) ((uint32_t)__ballot((pred)))
#elif defined(__CUDACC__)
  #include <cuda_runtime.h>
  #define NM_DEVICE __device__ __forceinline__
  #define NM_GLOBAL __global__
  #define NM_WAVE_SIZE 32
  #define NM_SHFL_XOR(val, lane_mask) __shfl_xor_sync(0xffffffffu, (val), (lane_mask))
  #define NM_BALLOT32(pred) __ballot_sync(0xffffffffu, (pred))
#else
  #define NM_DEVICE static inline
  #define NM_GLOBAL
  #define NM_WAVE_SIZE 32
#endif

// RoPE layout codes matching Rust `RopeLayout`.
#define NM_ROPE_ROTATE_HALF 0u
#define NM_ROPE_INTERLEAVED 1u
#define NM_ROPE_PROPORTIONAL_HALF 2u

// Engine KV cache element dtype codes matching Rust `KvDtype`.
#define NM_KV_DTYPE_F32  0u
#define NM_KV_DTYPE_BF16 1u
#define NM_KV_DTYPE_F16  2u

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

NM_DEVICE void nm_wave_reduce_min_pair(float& cost, uint32_t& idx) {
    for (int offset = NM_WAVE_SIZE >> 1; offset > 0; offset >>= 1) {
        float oc = NM_SHFL_XOR(cost, offset);
        uint32_t oi = NM_SHFL_XOR(idx, offset);
        if (oc < cost || (oc == cost && oi < idx)) {
            cost = oc;
            idx = oi;
        }
    }
}

NM_DEVICE void nm_wave_reduce_min_triple(float& cost, uint32_t& bi, uint32_t& bj) {
    for (int offset = NM_WAVE_SIZE >> 1; offset > 0; offset >>= 1) {
        float oc = NM_SHFL_XOR(cost, offset);
        uint32_t oi = NM_SHFL_XOR(bi, offset);
        uint32_t oj = NM_SHFL_XOR(bj, offset);
        if (oc < cost || (oc == cost && oi < bi)) {
            cost = oc;
            bi = oi;
            bj = oj;
        }
    }
}

NM_DEVICE float nm_apply_rope_pair(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ inv_freq,
    uint32_t k,
    uint32_t half_rotary,
    uint32_t head_dim,
    uint32_t rope_layout,
    float pos
) {
    float angle = pos * inv_freq[k];
    float s, c;
    sincosf(angle, &s, &c);
    if (rope_layout == NM_ROPE_ROTATE_HALF || rope_layout == NM_ROPE_PROPORTIONAL_HALF) {
        uint32_t stride = (rope_layout == NM_ROPE_PROPORTIONAL_HALF) ? (head_dim >> 1) : half_rotary;
        float lo = src[k];
        float hi = src[k + stride];
        float r0 = lo * c - hi * s;
        float r1 = hi * c + lo * s;
        dst[k] = r0;
        dst[k + stride] = r1;
        return r0 * r0 + r1 * r1;
    } else {
        uint32_t i0 = 2u * k;
        float x0 = src[i0];
        float x1 = src[i0 + 1u];
        float r0 = x0 * c - x1 * s;
        float r1 = x0 * s + x1 * c;
        dst[i0] = r0;
        dst[i0 + 1u] = r1;
        return r0 * r0 + r1 * r1;
    }
}

NM_DEVICE bool nm_is_nope_dim(uint32_t d, uint32_t head_dim, uint32_t rotary_dim, uint32_t rope_layout) {
    if (rope_layout == NM_ROPE_PROPORTIONAL_HALF) {
        uint32_t half_rot = rotary_dim >> 1;
        uint32_t half_head = head_dim >> 1;
        return (d >= half_rot && d < half_head) || (d >= half_head + half_rot);
    }
    return d >= rotary_dim;
}

NM_DEVICE void nm_inv_rope_bridge_one(
    const float* __restrict__ k_post_batch,
    const float* __restrict__ stored_pos,
    const float* __restrict__ inv_freq,
    float* __restrict__ k_pre_out,
    float* __restrict__ k_norm_out,
    uint32_t b,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout
) {
    uint32_t tid = threadIdx.x;
    uint32_t half_rot = rotary_dim >> 1;
    const float* src = k_post_batch + (uint64_t)b * head_dim;
    float* dst = k_pre_out + (uint64_t)b * head_dim;
    float neg_pos = -stored_pos[b];

    float local_sq = 0.0f;
    for (uint32_t k = tid; k < half_rot; k += blockDim.x) {
        local_sq += nm_apply_rope_pair(src, dst, inv_freq, k, half_rot, head_dim, rope_layout, neg_pos);
    }
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        if (nm_is_nope_dim(d, head_dim, rotary_dim, rope_layout)) {
            float x = src[d];
            dst[d] = x;
            local_sq += x * x;
        }
    }
    local_sq = nm_wave_reduce_sum(local_sq);

    __shared__ float s_wave[32];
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
    nm_inv_rope_bridge_one(
        k_post_batch, stored_pos, inv_freq, k_pre_out, k_norm_out,
        blockIdx.x, head_dim, rotary_dim, rope_layout
    );
}

// Kernel 1b: Batched multi-head inverse-RoPE across `num_heads` heads in one launch.
// Grid: (batch_count, num_heads, 1), Block: (min(256, next_pow2(head_dim)), 1, 1)
NM_GLOBAL void nm_inv_rope_bridge_batched(
    const float* __restrict__ k_post_batch, // [H, B, head_dim]
    const float* __restrict__ stored_pos,   // [H, B] (or broadcast [B] if pos_stride == 0)
    const float* __restrict__ inv_freq,     // [rotary_dim / 2]
    float* __restrict__ k_pre_out,          // [H, B, head_dim]
    float* __restrict__ k_norm_out,         // [H, B]
    uint32_t batch_count,
    uint32_t pos_stride,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout
) {
    uint64_t h = blockIdx.y;
    uint64_t vec_off = h * batch_count * head_dim;
    uint64_t norm_off = h * batch_count;
    uint64_t pos_off = h * pos_stride;
    nm_inv_rope_bridge_one(
        k_post_batch + vec_off,
        stored_pos + pos_off,
        inv_freq,
        k_pre_out + vec_off,
        k_norm_out + norm_off,
        blockIdx.x,
        head_dim,
        rotary_dim,
        rope_layout
    );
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

NM_DEVICE void nm_materialize_frame_one(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    const float* __restrict__ delta_pos,
    const float* __restrict__ slot_mass,
    const float* __restrict__ inv_freq,
    float* __restrict__ k_frame_out,
    float* __restrict__ v_frame_out,
    float* __restrict__ attn_bias_out,
    uint32_t slot,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout,
    float mass_bias_alpha,
    float mass_bias_max
) {
    uint32_t tid = threadIdx.x;
    uint32_t half_rot = rotary_dim >> 1;

    const float* ks = k_src + (uint64_t)slot * head_dim;
    const float* vs = v_src + (uint64_t)slot * head_dim;
    float* kd = k_frame_out + (uint64_t)slot * head_dim;
    float* vd = v_frame_out + (uint64_t)slot * head_dim;
    float dpos = delta_pos[slot];

    for (uint32_t k = tid; k < half_rot; k += blockDim.x) {
        (void)nm_apply_rope_pair(ks, kd, inv_freq, k, half_rot, head_dim, rope_layout, dpos);
    }
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        if (nm_is_nope_dim(d, head_dim, rotary_dim, rope_layout)) {
            kd[d] = ks[d];
        }
    }
    if ((head_dim & 3u) == 0u) {
        uint32_t d4 = head_dim >> 2;
        const float4* vs4 = reinterpret_cast<const float4*>(vs);
        float4* vd4 = reinterpret_cast<float4*>(vd);
        for (uint32_t d = tid; d < d4; d += blockDim.x) {
            vd4[d] = vs4[d];
        }
    } else {
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            vd[d] = vs[d];
        }
    }
    if (tid == 0u) {
        float m = slot_mass[slot];
        attn_bias_out[slot] = (m > 1.0f) ? fminf(mass_bias_alpha * logf(m), mass_bias_max) : 0.0f;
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
    float mass_bias_alpha,
    float mass_bias_max
) {
    nm_materialize_frame_one(
        k_src, v_src, delta_pos, slot_mass, inv_freq,
        k_frame_out, v_frame_out, attn_bias_out,
        blockIdx.x, head_dim, rotary_dim, rope_layout, mass_bias_alpha, mass_bias_max
    );
}

// Kernel 4b: Batched multi-head frame materialization across `num_heads` heads in one launch.
// Grid: (n_slots, num_heads, 1), Block: (min(256, head_dim), 1, 1)
NM_GLOBAL void nm_materialize_frame_rope_batched(
    const float* __restrict__ k_src,     // [H, n_slots, head_dim]
    const float* __restrict__ v_src,     // [H, n_slots, head_dim]
    const float* __restrict__ delta_pos, // [H, n_slots] (or [n_slots] if delta_stride == 0)
    const float* __restrict__ slot_mass, // [H, n_slots]
    const float* __restrict__ inv_freq,  // [rotary_dim / 2]
    float* __restrict__ k_frame_out,     // [H, n_slots, head_dim]
    float* __restrict__ v_frame_out,     // [H, n_slots, head_dim]
    float* __restrict__ attn_bias_out,   // [H, n_slots]
    uint32_t n_slots,
    uint32_t delta_stride,
    uint32_t head_dim,
    uint32_t rotary_dim,
    uint32_t rope_layout,
    float mass_bias_alpha,
    float mass_bias_max
) {
    uint64_t h = blockIdx.y;
    uint64_t vec_off = h * n_slots * head_dim;
    uint64_t slot_off = h * n_slots;
    uint64_t delta_off = h * delta_stride;
    nm_materialize_frame_one(
        k_src + vec_off,
        v_src + vec_off,
        delta_pos + delta_off,
        slot_mass + slot_off,
        inv_freq,
        k_frame_out + vec_off,
        v_frame_out + vec_off,
        attn_bias_out + slot_off,
        blockIdx.x,
        head_dim,
        rotary_dim,
        rope_layout,
        mass_bias_alpha,
        mass_bias_max
    );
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

#define NM_FUSED_MAX_WELLS 1024u

NM_DEVICE void nm_normalize_k_unit_one(
    const float* __restrict__ k_pre,
    const float* __restrict__ k_norm,
    float* __restrict__ k_unit,
    uint32_t i,
    uint32_t head_dim
) {
    float norm = k_norm[i];
    float inv = (norm > 1e-8f) ? (1.0f / norm) : 0.0f;
    const float* src = k_pre + (uint64_t)i * head_dim;
    float* dst = k_unit + (uint64_t)i * head_dim;
    if ((head_dim & 3u) == 0u) {
        uint32_t d4 = head_dim >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (uint32_t d = threadIdx.x; d < d4; d += blockDim.x) {
            float4 v = src4[d];
            v.x *= inv;
            v.y *= inv;
            v.z *= inv;
            v.w *= inv;
            dst4[d] = v;
        }
    } else {
        for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dst[d] = src[d] * inv;
        }
    }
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
    nm_normalize_k_unit_one(k_pre, k_norm, k_unit, i, head_dim);
}

// Kernel 5a-batched: Normalize k_pre[H, n_wells, head_dim] into k_unit[H, n_wells, head_dim].
// Grid: (n_wells, num_heads, 1), Block: (64 or 128 or 256, 1, 1)
NM_GLOBAL void nm_normalize_k_unit_batched(
    const float* __restrict__ k_pre,
    const float* __restrict__ k_norm,
    float* __restrict__ k_unit,
    uint32_t n_wells,
    uint32_t head_dim
) {
    uint32_t i = blockIdx.x;
    if (i >= n_wells) return;
    uint64_t h = blockIdx.y;
    uint64_t vec_off = h * n_wells * head_dim;
    uint64_t norm_off = h * n_wells;
    nm_normalize_k_unit_one(k_pre + vec_off, k_norm + norm_off, k_unit + vec_off, i, head_dim);
}

NM_DEVICE void nm_init_dist_row(
    const float* __restrict__ k_unit,
    const float* __restrict__ mass,
    const float* __restrict__ read_ema,
    const uint16_t* __restrict__ topics,
    float* __restrict__ dist_mat,
    NmPairResult* __restrict__ row_best,
    float* s_ki,
    float* s_wcost,
    uint32_t* s_wj,
    uint32_t i,
    uint32_t n_wells,
    uint32_t stride,
    uint32_t head_dim,
    const NmMergeParams& p
) {
    uint32_t tid = threadIdx.x;
    const float* ki_glb = k_unit + (uint64_t)i * head_dim;
    uint32_t lane = tid % NM_WAVE_SIZE;
    uint32_t wid = tid / NM_WAVE_SIZE;
    uint32_t nwaves = blockDim.x / NM_WAVE_SIZE;

    if (tid == 0u) {
        dist_mat[(uint64_t)i * stride + i] = 0.0f;
    }

    float mass_i = mass[i];
    float read_i = read_ema[i];
    uint16_t top_i = topics[i];

    float best_cost = 3.402823466e+38f;
    uint32_t best_j = i;

    if (head_dim == 256u && NM_WAVE_SIZE == 32) {
        // Register-pinned ki: 2 float4s per lane across all 32 lanes (zero LDS traffic).
        const float4* ki4 = reinterpret_cast<const float4*>(ki_glb);
        float4 a0 = ki4[lane];
        float4 a1 = ki4[lane + 32u];
        for (uint32_t j = i + 1u + wid; j < n_wells; j += nwaves) {
            const float4* kj4 = reinterpret_cast<const float4*>(k_unit + (uint64_t)j * 256u);
            float4 b0 = kj4[lane];
            float4 b1 = kj4[lane + 32u];
            float dot = a0.x * b0.x + a0.y * b0.y + a0.z * b0.z + a0.w * b0.w
                      + a1.x * b1.x + a1.y * b1.y + a1.z * b1.z + a1.w * b1.w;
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
    } else if (head_dim == 128u && NM_WAVE_SIZE == 32) {
        // Register-pinned ki: 1 float4 per lane across all 32 lanes (zero LDS traffic).
        const float4* ki4 = reinterpret_cast<const float4*>(ki_glb);
        float4 a0 = ki4[lane];
        for (uint32_t j = i + 1u + wid; j < n_wells; j += nwaves) {
            const float4* kj4 = reinterpret_cast<const float4*>(k_unit + (uint64_t)j * 128u);
            float4 b0 = kj4[lane];
            float dot = a0.x * b0.x + a0.y * b0.y + a0.z * b0.z + a0.w * b0.w;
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
    } else {
        bool use_smem = (head_dim <= 512u);
        if (use_smem) {
            for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
                s_ki[d] = ki_glb[d];
            }
            __syncthreads();
        }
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
    }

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

// Kernel 5b: Build symmetric pairwise cosine-distance matrix and initial row_best[0..n_wells).
// Register-pinned wave32 float4 dot products for D=128/256; LDS fallback otherwise.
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
    if (i >= n_wells) return;
    __shared__ float s_ki[512];
    __shared__ float s_wcost[32];
    __shared__ uint32_t s_wj[32];
    nm_init_dist_row(
        k_unit, mass, read_ema, topics, dist_mat, row_best,
        s_ki, s_wcost, s_wj, i, n_wells, stride, head_dim, p
    );
}

// Kernel 5b-batched: Balanced complementary-row pairing across `num_heads` heads.
// Every block handles rows `b` and `(n_wells - 1 - b)` so every block computes exactly (n_wells - 1)
// dot products, eliminating triangular load imbalance across WGPs/SMs.
// Grid: ((n_wells + 1) / 2, num_heads, 1), Block: (256, 1, 1)
NM_GLOBAL void nm_init_dist_and_row_best_batched(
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
    uint32_t b = blockIdx.x;
    uint32_t i0 = b;
    if (i0 >= n_wells) return;
    uint64_t h = blockIdx.y;
    uint64_t vec_off = h * n_wells * head_dim;
    uint64_t sc_off = h * n_wells;
    uint64_t dist_off = h * stride * stride;

    const float* h_ku = k_unit + vec_off;
    const float* h_mass = mass + sc_off;
    const float* h_read = read_ema + sc_off;
    const uint16_t* h_top = topics + sc_off;
    float* h_dist = dist_mat + dist_off;
    NmPairResult* h_rb = row_best + sc_off;

    __shared__ float s_ki[512];
    __shared__ float s_wcost[32];
    __shared__ uint32_t s_wj[32];

    nm_init_dist_row(
        h_ku, h_mass, h_read, h_top, h_dist, h_rb,
        s_ki, s_wcost, s_wj, i0, n_wells, stride, head_dim, p
    );
    uint32_t i1 = (n_wells - 1u) - b;
    if (i1 > i0) {
        __syncthreads();
        nm_init_dist_row(
            h_ku, h_mass, h_read, h_top, h_dist, h_rb,
            s_ki, s_wcost, s_wj, i1, n_wells, stride, head_dim, p
        );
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

NM_DEVICE float nm_merge_cost_from_sim(
    float sim,
    float mass_i,
    float mass_j,
    float read_i,
    float read_j,
    uint16_t top_i,
    uint16_t top_j,
    const NmMergeParams& p
) {
    float cos_sim = fminf(fmaxf(sim, -1.0f), 1.0f);
    float dist = fmaxf(1.0f - cos_sim, 0.0f);
    return nm_merge_cost_from_dist(dist, mass_i, mass_j, read_i, read_j, top_i, top_j, p);
}

// Map linear upper-triangular tile index t in [0, T*(T+1)/2) -> (bi, bj) with 0 <= bi <= bj < T.
NM_DEVICE void nm_tri_tile_coords(
    uint32_t t,
    uint32_t num_tiles,
    uint32_t& bi,
    uint32_t& bj
) {
    uint32_t row = 0u;
    uint32_t rem = t;
    while (rem >= (num_tiles - row)) {
        rem -= (num_tiles - row);
        ++row;
    }
    bi = row;
    bj = row + rem;
}

// Kernel 5f-init: 64x64 register-tiled symmetric Gram matrix with fused normalization.
// Computes sim_mat[h, i, j] = dot(k_pre[i] / k_norm[i], k_pre[j] / k_norm[j]) directly from
// k_pre and k_norm (zero k_unit scratch buffer), writing both upper and transposed lower tiles
// 100% coalesced through shared memory.
// Precondition: (head_dim & 15u) == 0u.
// Grid: (T*(T+1)/2, num_heads, 1) where T = (n_wells + 63) / 64. Block: (256, 1, 1).
NM_GLOBAL void nm_init_sim_tiled64_batched(
    const float* __restrict__ k_pre,   // [H, n_wells, head_dim]
    const float* __restrict__ k_norm,  // [H, n_wells]
    float* __restrict__ sim_mat,       // [H, stride, stride]
    uint32_t n_wells,
    uint32_t stride,
    uint32_t head_dim,
    uint32_t num_tiles
) {
    uint32_t bi, bj;
    nm_tri_tile_coords(blockIdx.x, num_tiles, bi, bj);
    uint64_t h = blockIdx.y;
    const float* h_k = k_pre + h * n_wells * head_dim;
    const float* h_kn = k_norm + h * n_wells;
    float* h_sim = sim_mat + h * stride * stride;

    uint32_t i0 = bi * 64u;
    uint32_t j0 = bj * 64u;
    uint32_t tid = threadIdx.x;
    uint32_t tx = tid & 15u;
    uint32_t ty = tid >> 4;
    uint32_t load_row = tid >> 2;
    uint32_t load_k4 = (tid & 3u) << 2;

    __shared__ float s_buf[64 * 65];
    float* sA = s_buf;
    float* sB = s_buf + 16 * 65;

    float acc[4][4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc[m][n] = 0.0f;
        }
    }

    uint32_t gi = i0 + load_row;
    uint32_t gj = j0 + load_row;
    bool valid_i = (gi < n_wells);
    bool valid_j = (gj < n_wells);
    float inv_ni = 0.0f;
    if (valid_i) {
        float ni = h_kn[gi];
        inv_ni = (ni > 1e-8f) ? (1.0f / ni) : 0.0f;
    }
    float inv_nj = inv_ni;
    if (bi != bj) {
        inv_nj = 0.0f;
        if (valid_j) {
            float nj = h_kn[gj];
            inv_nj = (nj > 1e-8f) ? (1.0f / nj) : 0.0f;
        }
    }

    for (uint32_t kb = 0u; kb < head_dim; kb += 16u) {
        float4 va = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid_i) {
            va = *reinterpret_cast<const float4*>(h_k + (uint64_t)gi * head_dim + kb + load_k4);
            va.x *= inv_ni;
            va.y *= inv_ni;
            va.z *= inv_ni;
            va.w *= inv_ni;
        }
        sA[(load_k4 + 0u) * 65u + load_row] = va.x;
        sA[(load_k4 + 1u) * 65u + load_row] = va.y;
        sA[(load_k4 + 2u) * 65u + load_row] = va.z;
        sA[(load_k4 + 3u) * 65u + load_row] = va.w;

        float4 vb = va;
        if (bi != bj) {
            vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (valid_j) {
                vb = *reinterpret_cast<const float4*>(h_k + (uint64_t)gj * head_dim + kb + load_k4);
                vb.x *= inv_nj;
                vb.y *= inv_nj;
                vb.z *= inv_nj;
                vb.w *= inv_nj;
            }
        }
        sB[(load_k4 + 0u) * 65u + load_row] = vb.x;
        sB[(load_k4 + 1u) * 65u + load_row] = vb.y;
        sB[(load_k4 + 2u) * 65u + load_row] = vb.z;
        sB[(load_k4 + 3u) * 65u + load_row] = vb.w;

        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            float a0 = sA[kk * 65u + ty];
            float a1 = sA[kk * 65u + ty + 16u];
            float a2 = sA[kk * 65u + ty + 32u];
            float a3 = sA[kk * 65u + ty + 48u];
            float b0 = sB[kk * 65u + tx];
            float b1 = sB[kk * 65u + tx + 16u];
            float b2 = sB[kk * 65u + tx + 32u];
            float b3 = sB[kk * 65u + tx + 48u];

            acc[0][0] = fmaf(a0, b0, acc[0][0]);
            acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]);
            acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]);
            acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]);
            acc[1][3] = fmaf(a1, b3, acc[1][3]);
            acc[2][0] = fmaf(a2, b0, acc[2][0]);
            acc[2][1] = fmaf(a2, b1, acc[2][1]);
            acc[2][2] = fmaf(a2, b2, acc[2][2]);
            acc[2][3] = fmaf(a2, b3, acc[2][3]);
            acc[3][0] = fmaf(a3, b0, acc[3][0]);
            acc[3][1] = fmaf(a3, b1, acc[3][1]);
            acc[3][2] = fmaf(a3, b2, acc[3][2]);
            acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        uint32_t r = ty + (uint32_t)m * 16u;
        uint32_t row_g = i0 + r;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t c = tx + (uint32_t)n * 16u;
            uint32_t col_g = j0 + c;
            float val = (row_g == col_g) ? 1.0f : acc[m][n];
            if (row_g < n_wells && col_g < n_wells) {
                h_sim[(uint64_t)row_g * stride + col_g] = val;
            }
            if (bi < bj) {
                s_buf[c * 65u + r] = val;
            }
        }
    }

    if (bi < bj) {
        __syncthreads();
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            uint32_t r = ty + (uint32_t)m * 16u;
            uint32_t row_g = j0 + r;
            if (row_g < n_wells) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    uint32_t c = tx + (uint32_t)n * 16u;
                    uint32_t col_g = i0 + c;
                    if (col_g < n_wells) {
                        h_sim[(uint64_t)row_g * stride + col_g] = s_buf[r * 65u + c];
                    }
                }
            }
        }
    }
}

// Fallback symmetric Gram matrix builder for arbitrary non-16-aligned head_dim.
// Grid: (n_wells, num_heads, 1), Block: (256, 1, 1).
NM_GLOBAL void nm_init_sim_generic_batched(
    const float* __restrict__ k_pre,   // [H, n_wells, head_dim]
    const float* __restrict__ k_norm,  // [H, n_wells]
    float* __restrict__ sim_mat,       // [H, stride, stride]
    uint32_t n_wells,
    uint32_t stride,
    uint32_t head_dim
) {
    uint32_t i = blockIdx.x;
    if (i >= n_wells) return;
    uint64_t h = blockIdx.y;
    const float* h_k = k_pre + h * n_wells * head_dim;
    const float* h_kn = k_norm + h * n_wells;
    float* h_sim = sim_mat + h * stride * stride;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid % NM_WAVE_SIZE;
    uint32_t wid = tid / NM_WAVE_SIZE;
    uint32_t nwaves = blockDim.x / NM_WAVE_SIZE;

    if (tid == 0u) {
        h_sim[(uint64_t)i * stride + i] = 1.0f;
    }

    float ni = h_kn[i];
    float inv_ni = (ni > 1e-8f) ? (1.0f / ni) : 0.0f;
    const float* ki = h_k + (uint64_t)i * head_dim;

    for (uint32_t j = i + 1u + wid; j < n_wells; j += nwaves) {
        const float* kj = h_k + (uint64_t)j * head_dim;
        float nj = h_kn[j];
        float inv_nj = (nj > 1e-8f) ? (1.0f / nj) : 0.0f;
        float dot = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += NM_WAVE_SIZE) {
            dot += ki[d] * kj[d];
        }
        dot = nm_wave_reduce_sum(dot);
        if (lane == 0u) {
            float sim = dot * inv_ni * inv_nj;
            h_sim[(uint64_t)i * stride + j] = sim;
            h_sim[(uint64_t)j * stride + i] = sim;
        }
    }
}

// Kernel 5f: Fused persistent-workgroup merge loop with O(N) bilinear Gram-matrix update.
// Runs all (n_start - target_cap) compaction steps inside a single kernel launch (1 workgroup per
// head) with LDS-resident metadata (`s_row_cost`, `s_row_j`, `s_mass`, `s_read`, `s_norm`,
// `s_topic`), exact bilinear Gram updates (zero D-dim dot products or k_unit reads during the
// loop), coalesced symmetric fast-path row updates, and wave-parallel row rescans.
// Eliminates O(B) kernel dispatch barriers and scales across all WGPs/SMs on AMD and NVIDIA GPUs.
// Precondition: n_start <= NM_FUSED_MAX_WELLS (1024); sim_mat initialized with raw cosine sims.
// Grid: (num_heads, 1, 1), Block: (256 or 512, 1, 1) (multiple of NM_WAVE_SIZE).
NM_GLOBAL void nm_merge_loop_fused(
    float* __restrict__ k_pre,              // [H, n_start, head_dim]
    float* __restrict__ v_gist,             // [H, n_start, head_dim]
    float* __restrict__ k_norm,             // [H, n_start]
    float* __restrict__ mass,               // [H, n_start]
    double* __restrict__ true_pos,          // [H, n_start]
    float* __restrict__ read_ema,           // [H, n_start]
    uint16_t* __restrict__ topics,          // [H, n_start]
    float* __restrict__ sim_mat,            // [H, n_start, n_start]
    NmPairResult* __restrict__ row_best,    // [H, n_start]
    NmPairResult* __restrict__ global_best, // [H]
    uint32_t n_start,
    uint32_t target_cap,
    uint32_t head_dim,
    NmMergeParams p
) {
    if (n_start <= target_cap || n_start > NM_FUSED_MAX_WELLS) return;

    uint64_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid % NM_WAVE_SIZE;
    uint32_t wid = tid / NM_WAVE_SIZE;
    uint32_t nwaves = blockDim.x / NM_WAVE_SIZE;
    uint32_t stride = n_start;

    uint64_t vec_off = h * n_start * head_dim;
    uint64_t sc_off = h * n_start;
    uint64_t sim_off = h * stride * stride;

    float* h_k_pre = k_pre + vec_off;
    float* h_v_gist = v_gist + vec_off;
    float* h_k_norm = k_norm + sc_off;
    float* h_mass = mass + sc_off;
    double* h_tpos = true_pos + sc_off;
    float* h_read = read_ema + sc_off;
    uint16_t* h_topics = topics + sc_off;
    float* h_sim = sim_mat + sim_off;
    NmPairResult* h_rb = row_best + sc_off;
    NmPairResult* h_gb = global_best + h;

    __shared__ float s_row_cost[NM_FUSED_MAX_WELLS];
    __shared__ uint16_t s_row_j[NM_FUSED_MAX_WELLS];
    __shared__ float s_mass[NM_FUSED_MAX_WELLS];
    __shared__ float s_read[NM_FUSED_MAX_WELLS];
    __shared__ float s_norm[NM_FUSED_MAX_WELLS];
    __shared__ uint16_t s_topic[NM_FUSED_MAX_WELLS];
    // 1024-bit dirty bitmask (128 bytes): never overflows even if 100% of rows tie.
    __shared__ uint32_t s_dirty_mask[NM_FUSED_MAX_WELLS >> 5];
    __shared__ float s_wave_cost[32];
    __shared__ uint32_t s_wave_i[32];
    __shared__ uint32_t s_wave_j[32];
    __shared__ float s_wave_sq[32];

    // Prologue 1: load per-well scalar metadata into LDS.
    for (uint32_t i = tid; i < n_start; i += blockDim.x) {
        s_mass[i] = h_mass[i];
        s_read[i] = h_read[i];
        s_norm[i] = h_k_norm[i];
        s_topic[i] = h_topics[i];
    }
    __syncthreads();

    // Prologue 2: compute initial row_best[0..n_start) directly in LDS from sim_mat.
    for (uint32_t r = wid; r < n_start; r += nwaves) {
        if (r + 1u >= n_start) {
            if (lane == 0u) {
                s_row_cost[r] = 3.402823466e+38f;
                s_row_j[r] = (uint16_t)r;
            }
            continue;
        }
        float mass_r = s_mass[r];
        float read_r = s_read[r];
        uint16_t top_r = s_topic[r];
        const float* srow = h_sim + (uint64_t)r * stride;
        float bc = 3.402823466e+38f;
        uint32_t bj = r + 1u;
        uint32_t j = r + 1u + lane;
        for (; j + NM_WAVE_SIZE < n_start; j += 2u * NM_WAVE_SIZE) {
            uint32_t j1 = j + NM_WAVE_SIZE;
            float s0 = srow[j];
            float s1 = srow[j1];
            float c0 = nm_merge_cost_from_sim(s0, mass_r, s_mass[j], read_r, s_read[j], top_r, s_topic[j], p);
            float c1 = nm_merge_cost_from_sim(s1, mass_r, s_mass[j1], read_r, s_read[j1], top_r, s_topic[j1], p);
            if (c0 < bc || (c0 == bc && j < bj)) { bc = c0; bj = j; }
            if (c1 < bc || (c1 == bc && j1 < bj)) { bc = c1; bj = j1; }
        }
        if (j < n_start) {
            float c0 = nm_merge_cost_from_sim(srow[j], mass_r, s_mass[j], read_r, s_read[j], top_r, s_topic[j], p);
            if (c0 < bc || (c0 == bc && j < bj)) { bc = c0; bj = j; }
        }
        nm_wave_reduce_min_pair(bc, bj);
        if (lane == 0u) {
            s_row_cost[r] = bc;
            s_row_j[r] = (uint16_t)bj;
        }
    }
    __syncthreads();

    for (uint32_t n = n_start; n > target_cap; --n) {
        // --- Step 1: Global minimum over s_row_cost[0..n-1) (1 workgroup barrier) ---
        uint32_t limit = n - 1u;
        float best_cost = 3.402823466e+38f;
        uint32_t best_i = 0xffffffffu;
        uint32_t best_j = 0xffffffffu;
        for (uint32_t idx = tid; idx < limit; idx += blockDim.x) {
            float c = s_row_cost[idx];
            if (c < best_cost || (c == best_cost && idx < best_i)) {
                best_cost = c;
                best_i = idx;
                best_j = (uint32_t)s_row_j[idx];
            }
        }
        nm_wave_reduce_min_triple(best_cost, best_i, best_j);
        if (lane == 0u) {
            s_wave_cost[wid] = best_cost;
            s_wave_i[wid] = best_i;
            s_wave_j[wid] = best_j;
        }
        if (tid < (NM_FUSED_MAX_WELLS >> 5)) {
            s_dirty_mask[tid] = 0u;
        }
        __syncthreads();

        // Every wave reduces s_wave_* in registers so all threads know (dst_idx, src_idx) directly.
        float wc = (lane < nwaves) ? s_wave_cost[lane] : 3.402823466e+38f;
        uint32_t wi = (lane < nwaves) ? s_wave_i[lane] : 0xffffffffu;
        uint32_t wj = (lane < nwaves) ? s_wave_j[lane] : 0xffffffffu;
        nm_wave_reduce_min_triple(wc, wi, wj);

        uint32_t dst_idx = wi;
        uint32_t src_idx = wj;
        uint32_t last_idx = n - 1u;
        if (dst_idx >= src_idx || src_idx > last_idx) break;

        // --- Step 2: Merge (dst_idx, src_idx) in k_pre/v_gist and compute new L2 norm ---
        float md = s_mass[dst_idx];
        float ms = s_mass[src_idx];
        float rd = s_read[dst_idx];
        float rs = s_read[src_idx];
        float nd_old = s_norm[dst_idx];
        float ns_old = s_norm[src_idx];
        float mt = md + ms;

        bool dst_heavy_src_young = (md >= p.sharpness_mass_ratio * ms) && (ms <= 2.0f) && (rd < 0.05f);
        bool src_heavy_dst_young = (ms >= p.sharpness_mass_ratio * md) && (md <= 2.0f) && (rs < 0.05f);

        float* kd = h_k_pre + (uint64_t)dst_idx * head_dim;
        float* ks = h_k_pre + (uint64_t)src_idx * head_dim;
        float* vd = h_v_gist + (uint64_t)dst_idx * head_dim;
        float* vs = h_v_gist + (uint64_t)src_idx * head_dim;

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
        if (lane == 0u) {
            s_wave_sq[wid] = local_sq;
        }
        __syncthreads();

        float v_sq = (lane < nwaves) ? s_wave_sq[lane] : 0.0f;
        v_sq = nm_wave_reduce_sum(v_sq);
        float new_norm = sqrtf(v_sq);
        float inv_norm = (new_norm > 1e-8f) ? (1.0f / new_norm) : 0.0f;

        // Exact bilinear Gram-matrix coefficients:
        // u_new = alpha * u_dst_old + beta * u_src_old
        float alpha, beta;
        if (dst_heavy_src_young) {
            alpha = 0.0f;
            beta = (ns_old > 1e-8f) ? 1.0f : 0.0f;
        } else if (src_heavy_dst_young) {
            alpha = (nd_old > 1e-8f) ? 1.0f : 0.0f;
            beta = 0.0f;
        } else {
            alpha = (wa * nd_old) * inv_norm;
            beta = (wb * ns_old) * inv_norm;
        }

        uint32_t new_n = n - 1u;

        // Swap-compact k_pre and v_gist (last_idx -> src_idx)
        if (src_idx != last_idx) {
            const float* kl = h_k_pre + (uint64_t)last_idx * head_dim;
            const float* vl = h_v_gist + (uint64_t)last_idx * head_dim;
            for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
                ks[d] = kl[d];
                vs[d] = vl[d];
            }
        }

        if (tid == 0u) {
            s_norm[dst_idx] = new_norm;
            h_tpos[dst_idx] = ((double)md * h_tpos[dst_idx] + (double)ms * h_tpos[src_idx]) / (double)mt;
            s_mass[dst_idx] = mt;
            s_read[dst_idx] = fmaxf(rd, rs);
            if (dst_heavy_src_young || (!src_heavy_dst_young && ms > md)) {
                s_topic[dst_idx] = s_topic[src_idx];
            }
            if (src_idx != last_idx) {
                s_norm[src_idx] = s_norm[last_idx];
                h_tpos[src_idx] = h_tpos[last_idx];
                s_mass[src_idx] = s_mass[last_idx];
                s_read[src_idx] = s_read[last_idx];
                s_topic[src_idx] = s_topic[last_idx];
            }
            if (new_n <= target_cap) {
                h_gb[0].cost = wc;
                h_gb[0].i = dst_idx;
                h_gb[0].j = src_idx;
            }
        }

        if (new_n <= target_cap) {
            __syncthreads();
            break;
        }

        // --- Step 3: O(N) bilinear Gram-matrix update + swap-compact in one coalesced pass ---
        float* s_dst_row = h_sim + (uint64_t)dst_idx * stride;
        float* s_src_row = h_sim + (uint64_t)src_idx * stride;
        const float* s_last_row = h_sim + (uint64_t)last_idx * stride;

        for (uint32_t j = tid; j < new_n; j += blockDim.x) {
            if (j == dst_idx) {
                s_dst_row[dst_idx] = 1.0f;
            } else if (j == src_idx) {
                // Slot src_idx now holds old last_idx:
                float s_new = fmaf(alpha, s_dst_row[last_idx], beta * s_src_row[last_idx]);
                s_dst_row[src_idx] = s_new;
                s_src_row[dst_idx] = s_new;
                s_src_row[src_idx] = 1.0f;
            } else {
                float s_new = fmaf(alpha, s_dst_row[j], beta * s_src_row[j]);
                s_dst_row[j] = s_new;
                h_sim[(uint64_t)j * stride + dst_idx] = s_new;
                if (src_idx < new_n) {
                    float s_sw = s_last_row[j];
                    s_src_row[j] = s_sw;
                    h_sim[(uint64_t)j * stride + src_idx] = s_sw;
                }
            }
        }
        __syncthreads();

        // --- Step 4a: Fast-path row updates (coalesced symmetric reads) + zero-atomic dirty bitmask ---
        float mass_dst = s_mass[dst_idx];
        float read_dst = s_read[dst_idx];
        uint16_t top_dst = s_topic[dst_idx];
        float mass_src = (src_idx < new_n) ? s_mass[src_idx] : 0.0f;
        float read_src = (src_idx < new_n) ? s_read[src_idx] : 0.0f;
        uint16_t top_src = (src_idx < new_n) ? s_topic[src_idx] : 0u;

        // Round up to 32 so all lanes in every wave participate in NM_BALLOT32 uniformly.
        uint32_t aligned_n = (new_n + 31u) & ~31u;
        for (uint32_t r = tid; r < aligned_n; r += blockDim.x) {
            bool need_rescan = false;
            if (r < new_n) {
                if (r + 1u >= new_n) {
                    s_row_cost[r] = 3.402823466e+38f;
                    s_row_j[r] = (uint16_t)r;
                } else {
                    uint32_t prev_j = (uint32_t)s_row_j[r];
                    need_rescan = (r == dst_idx) || (r == src_idx) ||
                                  (prev_j == dst_idx) || (prev_j == src_idx) || (prev_j == last_idx);
                    if (!need_rescan) {
                        float mass_r = s_mass[r];
                        float read_r = s_read[r];
                        uint16_t top_r = s_topic[r];
                        float bc = s_row_cost[r];
                        uint32_t bj = prev_j;
                        if (dst_idx > r) {
                            float c = nm_merge_cost_from_sim(
                                s_dst_row[r], mass_r, mass_dst, read_r, read_dst, top_r, top_dst, p);
                            if (c < bc || (c == bc && dst_idx < bj)) {
                                bc = c;
                                bj = dst_idx;
                            }
                        }
                        if (src_idx < new_n && src_idx > r) {
                            float c = nm_merge_cost_from_sim(
                                s_src_row[r], mass_r, mass_src, read_r, read_src, top_r, top_src, p);
                            if (c < bc || (c == bc && src_idx < bj)) {
                                bc = c;
                                bj = src_idx;
                            }
                        }
                        s_row_cost[r] = bc;
                        s_row_j[r] = (uint16_t)bj;
                    }
                }
            }
            if (NM_WAVE_SIZE == 32) {
                uint32_t mask = NM_BALLOT32(need_rescan);
                if (lane == 0u) {
                    s_dirty_mask[r >> 5] = mask;
                }
            } else if (need_rescan) {
                atomicOr(&s_dirty_mask[r >> 5], 1u << (r & 31u));
            }
        }
        __syncthreads();

        // --- Step 4b: Cooperative wave-parallel rescan from dirty bitmask ---
        // Skip empty 32-row words via wave32 ballot and round-robin dirty rows across all waves
        // so both sparse updates and 100%-tied repetitive-key storms stay perfectly load-balanced.
        uint32_t nwords = (new_n + 31u) >> 5;
        uint32_t seen = 0u;
        if (NM_WAVE_SIZE == 32) {
            uint32_t my_word = (lane < nwords) ? s_dirty_mask[lane] : 0u;
            uint32_t active_words = NM_BALLOT32(my_word != 0u);
            while (active_words != 0u) {
                uint32_t w = (uint32_t)(__ffs((int)active_words) - 1);
                active_words &= (active_words - 1u);
                uint32_t m = s_dirty_mask[w];
                while (m != 0u) {
                    uint32_t bit = (uint32_t)(__ffs((int)m) - 1);
                    m &= (m - 1u);
                    if ((seen & (nwaves - 1u)) == wid) {
                        uint32_t r = (w << 5) + bit;
                        float mass_r = s_mass[r];
                        float read_r = s_read[r];
                        uint16_t top_r = s_topic[r];
                        const float* srow = h_sim + (uint64_t)r * stride;
                        float bc = 3.402823466e+38f;
                        uint32_t bj = r + 1u;
                        uint32_t j = r + 1u + lane;
                        for (; j + NM_WAVE_SIZE < new_n; j += 2u * NM_WAVE_SIZE) {
                            uint32_t j1 = j + NM_WAVE_SIZE;
                            float s0 = srow[j];
                            float s1 = srow[j1];
                            float c0 = nm_merge_cost_from_sim(s0, mass_r, s_mass[j], read_r, s_read[j], top_r, s_topic[j], p);
                            float c1 = nm_merge_cost_from_sim(s1, mass_r, s_mass[j1], read_r, s_read[j1], top_r, s_topic[j1], p);
                            if (c0 < bc || (c0 == bc && j < bj)) { bc = c0; bj = j; }
                            if (c1 < bc || (c1 == bc && j1 < bj)) { bc = c1; bj = j1; }
                        }
                        if (j < new_n) {
                            float c0 = nm_merge_cost_from_sim(srow[j], mass_r, s_mass[j], read_r, s_read[j], top_r, s_topic[j], p);
                            if (c0 < bc || (c0 == bc && j < bj)) { bc = c0; bj = j; }
                        }
                        nm_wave_reduce_min_pair(bc, bj);
                        if (lane == 0u) {
                            s_row_cost[r] = bc;
                            s_row_j[r] = (uint16_t)bj;
                        }
                    }
                    ++seen;
                }
            }
        } else {
            for (uint32_t w = 0u; w < nwords; ++w) {
                uint32_t m = s_dirty_mask[w];
                while (m != 0u) {
                    uint32_t bit = (uint32_t)(__ffs((int)m) - 1);
                    m &= (m - 1u);
                    if ((seen & (nwaves - 1u)) == wid) {
                        uint32_t r = (w << 5) + bit;
                        float mass_r = s_mass[r];
                        float read_r = s_read[r];
                        uint16_t top_r = s_topic[r];
                        const float* srow = h_sim + (uint64_t)r * stride;
                        float bc = 3.402823466e+38f;
                        uint32_t bj = r + 1u;
                        for (uint32_t j = r + 1u + lane; j < new_n; j += NM_WAVE_SIZE) {
                            float c0 = nm_merge_cost_from_sim(srow[j], mass_r, s_mass[j], read_r, s_read[j], top_r, s_topic[j], p);
                            if (c0 < bc || (c0 == bc && j < bj)) { bc = c0; bj = j; }
                        }
                        nm_wave_reduce_min_pair(bc, bj);
                        if (lane == 0u) {
                            s_row_cost[r] = bc;
                            s_row_j[r] = (uint16_t)bj;
                        }
                    }
                    ++seen;
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: flush compacted LDS metadata back to global memory.
    for (uint32_t i = tid; i < target_cap; i += blockDim.x) {
        h_k_norm[i] = s_norm[i];
        h_mass[i] = s_mass[i];
        h_read[i] = s_read[i];
        h_topics[i] = s_topic[i];
        h_rb[i].cost = s_row_cost[i];
        h_rb[i].i = i;
        h_rb[i].j = (uint32_t)s_row_j[i];
    }
}

// ============================================================================
// Tier 2 Orbital Recall: Batched GPU dense similarity scoring (`Q @ D^T`)
// Grid: (num_docs, num_queries, 1), Block: (128, 1, 1) — wave32 & wave64 safe.
// ============================================================================
NM_GLOBAL void nm_dense_score_batch(
    const float* __restrict__ queries, // [num_queries, dim]
    const float* __restrict__ docs,    // [num_docs, dim]
    float* __restrict__ scores_out,    // [num_queries, num_docs]
    uint32_t num_queries,
    uint32_t num_docs,
    uint32_t dim
) {
    uint32_t d_idx = blockIdx.x;
    uint32_t q_idx = blockIdx.y;
    if (d_idx >= num_docs || q_idx >= num_queries) return;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & (NM_WAVE_SIZE - 1u);
    uint32_t wave = tid / NM_WAVE_SIZE;
    uint32_t nwaves = blockDim.x / NM_WAVE_SIZE;

    const float* q = queries + (uint64_t)q_idx * dim;
    const float* doc = docs + (uint64_t)d_idx * dim;
    float acc = 0.0f;
    if ((dim & 3u) == 0u) {
        uint32_t dim4 = dim >> 2;
        const float4* q4 = reinterpret_cast<const float4*>(q);
        const float4* d4 = reinterpret_cast<const float4*>(doc);
        for (uint32_t k = tid; k < dim4; k += blockDim.x) {
            float4 a = q4[k];
            float4 b = d4[k];
            acc = fmaf(a.x, b.x, acc);
            acc = fmaf(a.y, b.y, acc);
            acc = fmaf(a.z, b.z, acc);
            acc = fmaf(a.w, b.w, acc);
        }
    } else {
        for (uint32_t k = tid; k < dim; k += blockDim.x) {
            acc = fmaf(q[k], doc[k], acc);
        }
    }

    acc = nm_wave_reduce_sum(acc);
    __shared__ float s_wave[8];
    if (lane == 0u) {
        s_wave[wave] = acc;
    }
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0u; w < nwaves; ++w) {
            total += s_wave[w];
        }
        scores_out[(uint64_t)q_idx * num_docs + d_idx] = total;
    }
}

// ============================================================================
// Zero-Copy GPU-to-GPU KV Cache Kernels (FP32 / BF16 / FP16, Arbitrary Stride)
// ============================================================================

NM_DEVICE float nm_bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16u;
    return __uint_as_float(u);
}

NM_DEVICE uint16_t nm_f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return (uint16_t)((u >> 16u) | 0x0040u);
    }
    uint32_t rounding_bias = 0x00007fffu + ((u >> 16u) & 1u);
    return (uint16_t)((u + rounding_bias) >> 16u);
}

NM_DEVICE float nm_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16u;
    uint32_t exp = (uint32_t)((h >> 10u) & 0x1fu);
    uint32_t mant = (uint32_t)(h & 0x03ffu);
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        float f = (float)mant * (1.0f / 16777216.0f);
        return (sign != 0u) ? -f : f;
    }
    uint32_t u;
    if (exp == 31u) {
        u = sign | 0x7f800000u | (mant << 13u);
    } else {
        u = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    return __uint_as_float(u);
}

NM_DEVICE uint16_t nm_f32_to_f16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t sign = (u >> 16u) & 0x8000u;
    uint32_t exp = (u >> 23u) & 0xffu;
    uint32_t mant = u & 0x007fffffu;
    if (exp == 0xffu) {
        if (mant != 0u) {
            return (uint16_t)(sign | 0x7e00u | (mant >> 13u));
        }
        return (uint16_t)(sign | 0x7c00u);
    }
    int32_t unbiased = (int32_t)exp - 127;
    if (unbiased > 15) {
        return (uint16_t)(sign | 0x7c00u);
    }
    if (unbiased < -14) {
        if (unbiased < -25) {
            return (uint16_t)sign;
        }
        uint32_t sig = mant | 0x00800000u;
        uint32_t shift = (uint32_t)(-14 - unbiased) + 13u;
        uint32_t half_ulp = 1u << (shift - 1u);
        uint32_t lsb = (sig >> shift) & 1u;
        uint32_t rounded = (sig + half_ulp - 1u + lsb) >> shift;
        return (uint16_t)(sign | rounded);
    }
    uint32_t h_exp = (uint32_t)(unbiased + 15);
    uint32_t h_bits = (h_exp << 10u) | (mant >> 13u);
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_bits & 1u) != 0u)) {
        h_bits += 1u;
    }
    return (uint16_t)(sign | h_bits);
}

NM_DEVICE float nm_kv_load(const void* base, uint64_t idx, uint32_t kv_dtype) {
    if (kv_dtype == NM_KV_DTYPE_BF16) {
        return nm_bf16_to_f32(reinterpret_cast<const uint16_t*>(base)[idx]);
    } else if (kv_dtype == NM_KV_DTYPE_F16) {
        return nm_f16_to_f32(reinterpret_cast<const uint16_t*>(base)[idx]);
    }
    return reinterpret_cast<const float*>(base)[idx];
}

NM_DEVICE void nm_kv_store(void* base, uint64_t idx, float val, uint32_t kv_dtype) {
    if (kv_dtype == NM_KV_DTYPE_BF16) {
        reinterpret_cast<uint16_t*>(base)[idx] = nm_f32_to_bf16_rne(val);
    } else if (kv_dtype == NM_KV_DTYPE_F16) {
        reinterpret_cast<uint16_t*>(base)[idx] = nm_f32_to_f16_rne(val);
    } else {
        reinterpret_cast<float*>(base)[idx] = val;
    }
}

// Kernel Z1: Zero-copy ingest directly from engine's FP32/BF16/FP16 KV cache device pointers
// into Narmer's VRAM-resident well pool with fused inverse-RoPE and L2 norm computation.
// Grid: (count, num_global_layers * num_kv_heads, 1), Block: (min(256, next_pow2(head_dim)), 1, 1)
NM_GLOBAL void nm_ingest_kv_cache_batched(
    const void* const* __restrict__ layer_k_ptrs, // [num_global_layers]
    const void* const* __restrict__ layer_v_ptrs, // [num_global_layers]
    const float* __restrict__ stored_pos_arr,     // optional [count] (null -> stored_pos_start + b)
    const float* __restrict__ inv_freq,           // [rotary_dim / 2]
    float* __restrict__ k_pre_wells,              // [H, well_stride, head_dim]
    float* __restrict__ v_wells,                  // [H, well_stride, head_dim]
    float* __restrict__ k_norm_wells,             // [H, well_stride]
    float* __restrict__ mass_wells,               // [H, well_stride]
    double* __restrict__ true_pos_wells,          // [H, well_stride]
    float* __restrict__ read_ema_wells,           // [H, well_stride]
    uint16_t* __restrict__ topic_wells,           // [H, well_stride]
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
    uint32_t rope_layout
) {
    uint32_t b = blockIdx.x;
    uint32_t h_global = blockIdx.y;
    if (b >= count) return;

    uint32_t layer = h_global / num_kv_heads;
    uint32_t kv_h = h_global % num_kv_heads;
    const void* lk = layer_k_ptrs[layer];
    const void* lv = layer_v_ptrs[layer];
    uint64_t kv_base = (uint64_t)(src_slot_start + b) * kv_slot_stride + (uint64_t)kv_h * kv_head_stride;

    uint64_t dst_slot = (uint64_t)h_global * well_stride + (uint64_t)(dst_well_offset + b);
    float* k_dst = k_pre_wells + dst_slot * head_dim;
    float* v_dst = v_wells + dst_slot * head_dim;

    uint32_t tid = threadIdx.x;
    uint32_t half_rot = rotary_dim >> 1;
    float neg_pos = -(stored_pos_arr ? stored_pos_arr[b] : (stored_pos_start + (float)b));

    float local_sq = 0.0f;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
#define NM_ACC_WALSH(idx, val)               \
    do {                                     \
        uint32_t _i = (idx);                 \
        float _v = (val);                    \
        w0 += (_i & 1u) ? -_v : _v;          \
        w1 += (_i & 2u) ? -_v : _v;          \
        w2 += (_i & 4u) ? -_v : _v;          \
        w3 += (_i & 8u) ? -_v : _v;          \
    } while (0)

    for (uint32_t k = tid; k < half_rot; k += blockDim.x) {
        float angle = neg_pos * inv_freq[k];
        float s, c;
        sincosf(angle, &s, &c);
        if (rope_layout == NM_ROPE_ROTATE_HALF || rope_layout == NM_ROPE_PROPORTIONAL_HALF) {
            uint32_t stride = (rope_layout == NM_ROPE_PROPORTIONAL_HALF) ? (head_dim >> 1) : half_rot;
            float lo = nm_kv_load(lk, kv_base + k, kv_dtype);
            float hi = nm_kv_load(lk, kv_base + k + stride, kv_dtype);
            float r0 = lo * c - hi * s;
            float r1 = hi * c + lo * s;
            k_dst[k] = r0;
            k_dst[k + stride] = r1;
            local_sq += r0 * r0 + r1 * r1;
            NM_ACC_WALSH(k, r0);
            NM_ACC_WALSH(k + stride, r1);
        } else {
            uint32_t i0 = 2u * k;
            float x0 = nm_kv_load(lk, kv_base + i0, kv_dtype);
            float x1 = nm_kv_load(lk, kv_base + i0 + 1u, kv_dtype);
            float r0 = x0 * c - x1 * s;
            float r1 = x0 * s + x1 * c;
            k_dst[i0] = r0;
            k_dst[i0 + 1u] = r1;
            local_sq += r0 * r0 + r1 * r1;
            NM_ACC_WALSH(i0, r0);
            NM_ACC_WALSH(i0 + 1u, r1);
        }
    }
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        if (nm_is_nope_dim(d, head_dim, rotary_dim, rope_layout)) {
            float x = nm_kv_load(lk, kv_base + d, kv_dtype);
            k_dst[d] = x;
            local_sq += x * x;
            NM_ACC_WALSH(d, x);
        }
        v_dst[d] = nm_kv_load(lv, kv_base + d, kv_dtype);
    }
#undef NM_ACC_WALSH

    local_sq = nm_wave_reduce_sum(local_sq);
    w0 = nm_wave_reduce_sum(w0);
    w1 = nm_wave_reduce_sum(w1);
    w2 = nm_wave_reduce_sum(w2);
    w3 = nm_wave_reduce_sum(w3);
    __shared__ float s_wave[5][32];
    uint32_t lane = tid % NM_WAVE_SIZE;
    uint32_t wid = tid / NM_WAVE_SIZE;
    if (lane == 0u) {
        s_wave[0][wid] = local_sq;
        s_wave[1][wid] = w0;
        s_wave[2][wid] = w1;
        s_wave[3][wid] = w2;
        s_wave[4][wid] = w3;
    }
    __syncthreads();

    if (wid == 0u) {
        uint32_t nwaves = (blockDim.x + NM_WAVE_SIZE - 1u) / NM_WAVE_SIZE;
        float v = (lane < nwaves) ? s_wave[0][lane] : 0.0f;
        float rw0 = (lane < nwaves) ? s_wave[1][lane] : 0.0f;
        float rw1 = (lane < nwaves) ? s_wave[2][lane] : 0.0f;
        float rw2 = (lane < nwaves) ? s_wave[3][lane] : 0.0f;
        float rw3 = (lane < nwaves) ? s_wave[4][lane] : 0.0f;
        v = nm_wave_reduce_sum(v);
        rw0 = nm_wave_reduce_sum(rw0);
        rw1 = nm_wave_reduce_sum(rw1);
        rw2 = nm_wave_reduce_sum(rw2);
        rw3 = nm_wave_reduce_sum(rw3);
        if (lane == 0u) {
            uint16_t tid4 = (uint16_t)(
                ((rw0 >= 0.0f) ? 1u : 0u) |
                ((rw1 >= 0.0f) ? 2u : 0u) |
                ((rw2 >= 0.0f) ? 4u : 0u) |
                ((rw3 >= 0.0f) ? 8u : 0u));
            k_norm_wells[dst_slot] = sqrtf(v);
            mass_wells[dst_slot] = 1.0f;
            true_pos_wells[dst_slot] = (double)(true_pos_start + (uint64_t)b);
            read_ema_wells[dst_slot] = 0.0f;
            topic_wells[dst_slot] = tid4;
        }
    }
}

// Kernel Z2: Zero-copy materialize Narmer VRAM wells directly into engine's FP32/BF16/FP16
// KV cache device pointers with fused forward-RoPE and bounded log-mass attention bias.
// Grid: (n_slots, num_global_layers * num_kv_heads, 1), Block: (min(256, next_pow2(head_dim)), 1, 1)
NM_GLOBAL void nm_materialize_wells_to_kv_cache_batched(
    const float* __restrict__ k_pre_wells, // [H, well_stride, head_dim]
    const float* __restrict__ v_wells,     // [H, well_stride, head_dim]
    const float* __restrict__ mass_wells,  // [H, well_stride]
    const float* __restrict__ delta_pos,   // optional [n_slots] (null -> dst_pos_start + slot)
    const float* __restrict__ inv_freq,    // [rotary_dim / 2]
    void* const* __restrict__ layer_k_ptrs, // [num_global_layers]
    void* const* __restrict__ layer_v_ptrs, // [num_global_layers]
    float* __restrict__ attn_bias_out,     // optional [H, bias_stride] (null -> skipped)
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
    float mass_bias_max
) {
    uint32_t slot = blockIdx.x;
    uint32_t h_global = blockIdx.y;
    if (slot >= n_slots) return;

    uint32_t layer = h_global / num_kv_heads;
    uint32_t kv_h = h_global % num_kv_heads;
    void* lk = layer_k_ptrs[layer];
    void* lv = layer_v_ptrs[layer];
    uint64_t kv_base = (uint64_t)(dst_slot_start + slot) * kv_slot_stride + (uint64_t)kv_h * kv_head_stride;

    uint64_t src_slot = (uint64_t)h_global * well_stride + (uint64_t)(src_well_offset + slot);
    const float* ks = k_pre_wells + src_slot * head_dim;
    const float* vs = v_wells + src_slot * head_dim;

    uint32_t tid = threadIdx.x;
    uint32_t half_rot = rotary_dim >> 1;
    float dpos = delta_pos ? delta_pos[slot] : (dst_pos_start + (float)slot);

    for (uint32_t k = tid; k < half_rot; k += blockDim.x) {
        float angle = dpos * inv_freq[k];
        float s, c;
        sincosf(angle, &s, &c);
        if (rope_layout == NM_ROPE_ROTATE_HALF || rope_layout == NM_ROPE_PROPORTIONAL_HALF) {
            uint32_t stride = (rope_layout == NM_ROPE_PROPORTIONAL_HALF) ? (head_dim >> 1) : half_rot;
            float lo = ks[k];
            float hi = ks[k + stride];
            nm_kv_store(lk, kv_base + k, lo * c - hi * s, kv_dtype);
            nm_kv_store(lk, kv_base + k + stride, hi * c + lo * s, kv_dtype);
        } else {
            uint32_t i0 = 2u * k;
            float x0 = ks[i0];
            float x1 = ks[i0 + 1u];
            nm_kv_store(lk, kv_base + i0, x0 * c - x1 * s, kv_dtype);
            nm_kv_store(lk, kv_base + i0 + 1u, x0 * s + x1 * c, kv_dtype);
        }
    }
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        if (nm_is_nope_dim(d, head_dim, rotary_dim, rope_layout)) {
            nm_kv_store(lk, kv_base + d, ks[d], kv_dtype);
        }
        nm_kv_store(lv, kv_base + d, vs[d], kv_dtype);
    }

    if (tid == 0u && attn_bias_out != nullptr) {
        float m = mass_wells[src_slot];
        float bias = (m > 1.0f) ? fminf(mass_bias_alpha * logf(m), mass_bias_max) : 0.0f;
        attn_bias_out[(uint64_t)h_global * bias_stride + dst_slot_start + slot] = bias;
    }
}

// Kernel Z3: Zero-copy composed-RoPE shift between arbitrary KV buffers (e.g. moving exact
// `[window]` / `[bridge]` tokens inside an engine's FP32/BF16/FP16 KV cache or via staging).
// Grid: (count, num_global_layers * num_kv_heads, 1), Block: (min(256, next_pow2(head_dim)), 1, 1)
NM_GLOBAL void nm_shift_kv_cache_batched(
    const void* const* __restrict__ src_k_ptrs, // [num_global_layers]
    const void* const* __restrict__ src_v_ptrs, // [num_global_layers]
    void* const* __restrict__ dst_k_ptrs,       // [num_global_layers]
    void* const* __restrict__ dst_v_ptrs,       // [num_global_layers]
    const float* __restrict__ inv_freq,         // [rotary_dim / 2]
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
    uint32_t rope_layout
) {
    uint32_t b = blockIdx.x;
    uint32_t h_global = blockIdx.y;
    if (b >= count) return;

    uint32_t layer = h_global / num_kv_heads;
    uint32_t kv_h = h_global % num_kv_heads;
    const void* sk = src_k_ptrs[layer];
    const void* sv = src_v_ptrs[layer];
    void* dk = dst_k_ptrs[layer];
    void* dv = dst_v_ptrs[layer];

    uint64_t s_base = (uint64_t)(src_slot_start + b) * src_slot_stride + (uint64_t)kv_h * src_head_stride;
    uint64_t d_base = (uint64_t)(dst_slot_start + b) * dst_slot_stride + (uint64_t)kv_h * dst_head_stride;

    uint32_t tid = threadIdx.x;
    uint32_t half_rot = rotary_dim >> 1;

    if (delta_pos == 0.0f || half_rot == 0u) {
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            nm_kv_store(dk, d_base + d, nm_kv_load(sk, s_base + d, src_dtype), dst_dtype);
            nm_kv_store(dv, d_base + d, nm_kv_load(sv, s_base + d, src_dtype), dst_dtype);
        }
        return;
    }

    for (uint32_t k = tid; k < half_rot; k += blockDim.x) {
        float angle = delta_pos * inv_freq[k];
        float s, c;
        sincosf(angle, &s, &c);
        if (rope_layout == NM_ROPE_ROTATE_HALF || rope_layout == NM_ROPE_PROPORTIONAL_HALF) {
            uint32_t stride = (rope_layout == NM_ROPE_PROPORTIONAL_HALF) ? (head_dim >> 1) : half_rot;
            float lo = nm_kv_load(sk, s_base + k, src_dtype);
            float hi = nm_kv_load(sk, s_base + k + stride, src_dtype);
            nm_kv_store(dk, d_base + k, lo * c - hi * s, dst_dtype);
            nm_kv_store(dk, d_base + k + stride, hi * c + lo * s, dst_dtype);
        } else {
            uint32_t i0 = 2u * k;
            float x0 = nm_kv_load(sk, s_base + i0, src_dtype);
            float x1 = nm_kv_load(sk, s_base + i0 + 1u, src_dtype);
            nm_kv_store(dk, d_base + i0, x0 * c - x1 * s, dst_dtype);
            nm_kv_store(dk, d_base + i0 + 1u, x0 * s + x1 * c, dst_dtype);
        }
    }
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        if (nm_is_nope_dim(d, head_dim, rotary_dim, rope_layout)) {
            nm_kv_store(dk, d_base + d, nm_kv_load(sk, s_base + d, src_dtype), dst_dtype);
        }
        nm_kv_store(dv, d_base + d, nm_kv_load(sv, s_base + d, src_dtype), dst_dtype);
    }
}

// Kernel Z4: Repack per-head well arrays from `src_stride` to `dst_stride` entirely in VRAM.
// Grid: (count, num_heads, 1), Block: (min(256, next_pow2(head_dim)), 1, 1)
NM_GLOBAL void nm_repack_wells_batched(
    const float* __restrict__ src_k,
    const float* __restrict__ src_v,
    const float* __restrict__ src_kn,
    const float* __restrict__ src_m,
    const double* __restrict__ src_tp,
    const float* __restrict__ src_r,
    const uint16_t* __restrict__ src_t,
    float* __restrict__ dst_k,
    float* __restrict__ dst_v,
    float* __restrict__ dst_kn,
    float* __restrict__ dst_m,
    double* __restrict__ dst_tp,
    float* __restrict__ dst_r,
    uint16_t* __restrict__ dst_t,
    uint32_t src_stride,
    uint32_t dst_stride,
    uint32_t count,
    uint32_t head_dim
) {
    uint32_t w = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (w >= count) return;

    uint64_t s_slot = (uint64_t)h * src_stride + w;
    uint64_t d_slot = (uint64_t)h * dst_stride + w;
    const float* sk = src_k + s_slot * head_dim;
    const float* sv = src_v + s_slot * head_dim;
    float* dk = dst_k + d_slot * head_dim;
    float* dv = dst_v + d_slot * head_dim;

    uint32_t tid = threadIdx.x;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        dk[d] = sk[d];
        dv[d] = sv[d];
    }
    if (tid == 0u) {
        dst_kn[d_slot] = src_kn[s_slot];
        dst_m[d_slot] = src_m[s_slot];
        dst_tp[d_slot] = src_tp[s_slot];
        dst_r[d_slot] = src_r[s_slot];
        dst_t[d_slot] = src_t[s_slot];
    }
}

#endif // device
#endif // NARMER_COMMON_H
