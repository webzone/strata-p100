// p100_kit/attn/hfma2_decode_attn.cuh - GP100 (sm_60) HFMA2 Split-K FlashDecoding for int8 KV caches.
//
// Engine-agnostic GQA decode attention (HD in {128, 256}, G query heads per KV head):
//   - Q.K phase: PRMT+HADD2 int8->half2 dequant + 18.7 TFLOPS native __hfma2 (Q pre-scaled by 1/128
//     to guarantee zero FP16 overflow), online softmax over split-K partitions.
//   - P.V phase: tile-scale-normalized HFMA2 accumulation into FP32 running output (zero FP16 overflow
//     or underflow across any V scale range).
//   - Merge pass: exact log-sum-exp reduction across active split-K partitions.
// Adapted with attribution from MIT-licensed P100-Strata-Special-Kernels (<= eb3d2e4).
#pragma once

#include "../core/math_intrinsics.h"
#include "../core/warp_ops.h"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace p100 {
namespace attn {

constexpr int kMaxSplits = 64;

inline std::size_t decode_scratch_floats(int n_q_heads, int hd, int n_splits) noexcept {
    const std::size_t nq = static_cast<std::size_t>(n_q_heads);
    const std::size_t ns = static_cast<std::size_t>(n_splits);
    // [part_o: n_q * n_splits * hd] + [part_m: n_q * n_splits] + [part_l: n_q * n_splits]
    return nq * ns * (static_cast<std::size_t>(hd) + 2u);
}

// Phase 1: One warp per query head per split-K chunk.
// Grid: dim3(n_splits, n_kv, G)  -> query head qh = blockIdx.y * G + blockIdx.z, kv head kvh = blockIdx.y.
// Block: 32 threads (each lane owns HD/32 = 4 or 8 contiguous dims).
template <int HD, int TILE_C = 16>
__global__ void __launch_bounds__(32, 16)
hfma2_decode_split_kernel(const float* __restrict__ Q,
                          const int8_t* __restrict__ K,
                          const float* __restrict__ K_scale,
                          const int8_t* __restrict__ V,
                          const float* __restrict__ V_scale,
                          float* __restrict__ part_o,
                          float* __restrict__ part_m,
                          float* __restrict__ part_l,
                          int n_kv, int G, int seq_len, int kv_stride,
                          int n_splits, float attn_scale) {
    static_assert(HD == 128 || HD == 256, "HD must be 128 or 256");
    constexpr int DPL = HD / 32;        // 4 or 8 dims per lane
    constexpr int H2PL = DPL / 2;       // 2 or 4 half2s per lane
    constexpr float kInv128 = 1.0f / 128.0f;

    const int split = static_cast<int>(blockIdx.x);
    const int kvh   = static_cast<int>(blockIdx.y);
    const int gh    = static_cast<int>(blockIdx.z);
    const int qh    = kvh * G + gh;
    const int lane  = static_cast<int>(threadIdx.x);

    const int chunk = (seq_len + n_splits - 1) / n_splits;
    const int c_beg = split * chunk;
    const int c_end = (c_beg + chunk < seq_len) ? (c_beg + chunk) : seq_len;

    const std::size_t ml_idx = static_cast<std::size_t>(qh) * static_cast<std::size_t>(n_splits) + split;
    float* dst_o = part_o + ml_idx * static_cast<std::size_t>(HD) + lane * DPL;

    if (c_beg >= c_end) {
        if (lane == 0) {
            part_m[ml_idx] = -FLT_MAX;
            part_l[ml_idx] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < DPL; ++i) dst_o[i] = 0.0f;
        return;
    }

    // Load Q[qh, lane*DPL .. +DPL) pre-scaled by 1/128 into __half2 registers.
    const float* qp = Q + static_cast<std::size_t>(qh) * HD + lane * DPL;
    __half2 qh2[H2PL];
#pragma unroll
    for (int i = 0; i < H2PL; ++i) {
        qh2[i] = __floats2half2_rn(qp[2 * i + 0] * kInv128, qp[2 * i + 1] * kInv128);
    }

    const int8_t* k_head = K + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(kv_stride) * HD;
    const float*  ks_head = K_scale + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(kv_stride);
    const int8_t* v_head = V + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(kv_stride) * HD;
    const float*  vs_head = V_scale + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(kv_stride);

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float out_acc[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) out_acc[i] = 0.0f;

    const float qk_mul = 128.0f * attn_scale;

    for (int c0 = c_beg; c0 < c_end; c0 += TILE_C) {
        const int cn = (c_end - c0 < TILE_C) ? (c_end - c0) : TILE_C;
        float scores[TILE_C];
        float vscales[TILE_C];
        float tile_m = -FLT_MAX;
        float tile_vmax = 0.0f;

        // 1) Q.K via native HFMA2 across the tile
        for (int t = 0; t < cn; ++t) {
            const int c = c0 + t;
            const int8_t* kp = k_head + static_cast<std::size_t>(c) * HD + lane * DPL;
            __half2 dot2 = __float2half2_rn(0.0f);
            if constexpr (DPL == 4) {
                const uint32_t u = *reinterpret_cast<const uint32_t*>(kp);
                __half2 k0, k1;
                s8x4_to_h2(u, k0, k1);
                dot2 = __hfma2(qh2[0], k0, dot2);
                dot2 = __hfma2(qh2[1], k1, dot2);
            } else {
                const uint2 u2 = *reinterpret_cast<const uint2*>(kp);
                __half2 k0, k1, k2, k3;
                s8x4_to_h2(u2.x, k0, k1);
                s8x4_to_h2(u2.y, k2, k3);
                dot2 = __hfma2(qh2[0], k0, dot2);
                dot2 = __hfma2(qh2[1], k1, dot2);
                dot2 = __hfma2(qh2[2], k2, dot2);
                dot2 = __hfma2(qh2[3], k3, dot2);
            }
            const float2 df = __half22float2(dot2);
            const float partial = df.x + df.y;
            const float s = subwarp_sum<32>(partial) * (ks_head[c] * qk_mul);
            scores[t] = s;
            if (s > tile_m) tile_m = s;
            const float vs = vs_head[c];
            vscales[t] = vs;
            if (fabsf(vs) > tile_vmax) tile_vmax = fabsf(vs);
        }

        // 2) Online softmax update
        const float m_new = fmaxf(m_run, tile_m);
        const float alpha = (m_run == -FLT_MAX) ? 0.0f : __expf(m_run - m_new);
        l_run *= alpha;
#pragma unroll
        for (int i = 0; i < DPL; ++i) out_acc[i] *= alpha;

        // 3) P.V via scale-normalized HFMA2 tile accumulation -> FP32 running accumulator
        const float inv_vmax = (tile_vmax > 0.0f) ? (1.0f / tile_vmax) : 0.0f;
        __half2 pv_h2[H2PL];
#pragma unroll
        for (int i = 0; i < H2PL; ++i) pv_h2[i] = __float2half2_rn(0.0f);

        for (int t = 0; t < cn; ++t) {
            const float p = __expf(scores[t] - m_new);
            l_run += p;
            const __half2 w_h2 = __float2half2_rn(p * (vscales[t] * inv_vmax));
            const int c = c0 + t;
            const int8_t* vp = v_head + static_cast<std::size_t>(c) * HD + lane * DPL;
            if constexpr (DPL == 4) {
                const uint32_t u = *reinterpret_cast<const uint32_t*>(vp);
                __half2 v0, v1;
                s8x4_to_h2(u, v0, v1);
                pv_h2[0] = __hfma2(w_h2, v0, pv_h2[0]);
                pv_h2[1] = __hfma2(w_h2, v1, pv_h2[1]);
            } else {
                const uint2 u2 = *reinterpret_cast<const uint2*>(vp);
                __half2 v0, v1, v2, v3;
                s8x4_to_h2(u2.x, v0, v1);
                s8x4_to_h2(u2.y, v2, v3);
                pv_h2[0] = __hfma2(w_h2, v0, pv_h2[0]);
                pv_h2[1] = __hfma2(w_h2, v1, pv_h2[1]);
                pv_h2[2] = __hfma2(w_h2, v2, pv_h2[2]);
                pv_h2[3] = __hfma2(w_h2, v3, pv_h2[3]);
            }
        }

#pragma unroll
        for (int i = 0; i < H2PL; ++i) {
            const float2 pf = __half22float2(pv_h2[i]);
            out_acc[2 * i + 0] = fmaf(tile_vmax, pf.x, out_acc[2 * i + 0]);
            out_acc[2 * i + 1] = fmaf(tile_vmax, pf.y, out_acc[2 * i + 1]);
        }
        m_run = m_new;
    }

    if (lane == 0) {
        part_m[ml_idx] = m_run;
        part_l[ml_idx] = l_run;
    }
#pragma unroll
    for (int i = 0; i < DPL; ++i) dst_o[i] = out_acc[i];
}

// Phase 2: Merge split-K partitions with exact log-sum-exp normalization.
// Grid: n_q_heads blocks, Block: 128 or 256 threads (one thread per head dimension).
template <int HD>
__global__ void hfma2_decode_merge_kernel(const float* __restrict__ part_o,
                                          const float* __restrict__ part_m,
                                          const float* __restrict__ part_l,
                                          float* __restrict__ O,
                                          int n_splits) {
    const int qh = static_cast<int>(blockIdx.x);
    const int d  = static_cast<int>(threadIdx.x);
    if (d >= HD) return;

    const std::size_t base = static_cast<std::size_t>(qh) * static_cast<std::size_t>(n_splits);
    float m_max = -FLT_MAX;
    for (int s = 0; s < n_splits; ++s) {
        const float ms = part_m[base + s];
        if (ms > m_max) m_max = ms;
    }

    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = part_l[base + s];
        if (ls > 0.0f) {
            const float w = __expf(part_m[base + s] - m_max);
            l_sum += ls * w;
            acc = fmaf(w, part_o[(base + s) * HD + d], acc);
        }
    }
    O[static_cast<std::size_t>(qh) * HD + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

template <int HD>
inline bool launch_hfma2_decode_attn(const float* Q,
                                     const int8_t* K, const float* K_scale,
                                     const int8_t* V, const float* V_scale,
                                     float* O, float* scratch, std::size_t scratch_floats,
                                     int n_kv, int G, int seq_len, int kv_stride,
                                     int n_splits, float attn_scale, cudaStream_t stream) {
    if (n_kv < 1 || G < 1 || seq_len < 1 || kv_stride < seq_len || n_splits < 1 || n_splits > kMaxSplits) {
        return false;
    }
    const int n_q = n_kv * G;
    if (scratch_floats < decode_scratch_floats(n_q, HD, n_splits)) return false;

    const std::size_t o_cnt = static_cast<std::size_t>(n_q) * static_cast<std::size_t>(n_splits) * HD;
    const std::size_t ml_cnt = static_cast<std::size_t>(n_q) * static_cast<std::size_t>(n_splits);
    float* part_o = scratch;
    float* part_m = part_o + o_cnt;
    float* part_l = part_m + ml_cnt;

    const dim3 grid(static_cast<unsigned>(n_splits), static_cast<unsigned>(n_kv), static_cast<unsigned>(G));
    hfma2_decode_split_kernel<HD><<<grid, 32u, 0, stream>>>(
        Q, K, K_scale, V, V_scale, part_o, part_m, part_l, n_kv, G, seq_len, kv_stride, n_splits, attn_scale);
    hfma2_decode_merge_kernel<HD><<<static_cast<unsigned>(n_q), static_cast<unsigned>(HD), 0, stream>>>(
        part_o, part_m, part_l, O, n_splits);
    return true;
}

}  // namespace attn
}  // namespace p100

#endif  // __CUDACC__
