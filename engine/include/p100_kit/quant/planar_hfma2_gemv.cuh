// p100_kit/quant/planar_hfma2_gemv.cuh - GP100 (sm_60) 18.7 TFLOPS native HFMA2+PRMT GEMV for Q8_P and Q4_P.
//
// Computes C[m, row] = dot(W_planar[row, :], A[m, :]) for m in [0..M) using 128-bit coalesced weight loads,
// IEEE-754 PRMT bit-packing into __half2, and native Pascal __hfma2 with FP32 block accumulation.
// Adapted with attribution from MIT-licensed P100-Strata-Special-Kernels (<= eb3d2e4).
#pragma once

#include "../core/math_intrinsics.h"
#include "../core/warp_ops.h"
#include "planar_layout.h"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace p100 {
namespace planar {

// ---- Q8_P W8A16/W8A32 HFMA2 GEMV (R=2 rows per warp, 4 warps = 8 rows per CTA) -------------------------
template <typename ActT, int MC, int R = 2>
__global__ void __launch_bounds__(128, 6)
q8p_hfma2_gemv_kernel(const ActT* __restrict__ A,
                      const int8_t* __restrict__ qs_base,
                      const uint16_t* __restrict__ d_base,
                      float* __restrict__ C, int N, int K) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * 4 + warp_id) * R;
    if (row0 >= N) return;

    const int nb = K >> 5;
    const int8_t* qs_r[R];
    const uint16_t* d_r[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        qs_r[r] = (row < N) ? (qs_base + static_cast<std::size_t>(row) * static_cast<std::size_t>(K)) : nullptr;
        d_r[r]  = (row < N) ? (d_base  + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb)) : nullptr;
    }

    float acc[R][MC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
    }

    const int bl   = lane >> 1;   // 0..15 blocks per warp iteration (512 elems)
    const int half = lane & 1;    // 0 or 1 (16 elems per lane)
    constexpr float kInv128 = 1.0f / 128.0f;

#pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            const int elem_off = (b << 5) + (half << 4);
            float dw128[R];
            uint4 qv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (qs_r[r] != nullptr) {
                    dw128[r] = __half2float(__ushort_as_half(__ldg(d_r[r] + b))) * 128.0f;
                    qv[r]    = __ldg(reinterpret_cast<const uint4*>(qs_r[r] + elem_off));
                } else {
                    dw128[r] = 0.0f;
                    qv[r]    = make_uint4(0u, 0u, 0u, 0u);
                }
            }
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                const ActT* ap = A + static_cast<std::size_t>(m) * static_cast<std::size_t>(K) + elem_off;
                __half2 ah[8];
                if constexpr (sizeof(ActT) == 4) {
                    const float4* fp = reinterpret_cast<const float4*>(ap);
                    const float4 a0 = __ldg(fp + 0), a1 = __ldg(fp + 1);
                    const float4 a2 = __ldg(fp + 2), a3 = __ldg(fp + 3);
                    ah[0] = __floats2half2_rn(a0.x * kInv128, a0.y * kInv128);
                    ah[1] = __floats2half2_rn(a0.z * kInv128, a0.w * kInv128);
                    ah[2] = __floats2half2_rn(a1.x * kInv128, a1.y * kInv128);
                    ah[3] = __floats2half2_rn(a1.z * kInv128, a1.w * kInv128);
                    ah[4] = __floats2half2_rn(a2.x * kInv128, a2.y * kInv128);
                    ah[5] = __floats2half2_rn(a2.z * kInv128, a2.w * kInv128);
                    ah[6] = __floats2half2_rn(a3.x * kInv128, a3.y * kInv128);
                    ah[7] = __floats2half2_rn(a3.z * kInv128, a3.w * kInv128);
                } else {
                    const uint4* hp = reinterpret_cast<const uint4*>(ap);
                    const uint4 h0 = __ldg(hp + 0), h1 = __ldg(hp + 1);
                    const __half2 scale = __float2half2_rn(kInv128);
                    const __half2* p0 = reinterpret_cast<const __half2*>(&h0);
                    const __half2* p1 = reinterpret_cast<const __half2*>(&h1);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        ah[i]     = __hmul2(p0[i], scale);
                        ah[i + 4] = __hmul2(p1[i], scale);
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (qs_r[r] != nullptr) {
                        __half2 s2 = __float2half2_rn(0.0f);
                        const uint32_t words[4] = {qv[r].x, qv[r].y, qv[r].z, qv[r].w};
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            __half2 w01, w23;
                            s8x4_to_h2(words[u], w01, w23);
                            s2 = __hfma2(ah[u * 2 + 0], w01, s2);
                            s2 = __hfma2(ah[u * 2 + 1], w23, s2);
                        }
                        const float2 sf = __half22float2(s2);
                        acc[r][m] = fmaf(sf.x + sf.y, dw128[r], acc[r][m]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < N) {
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                const float s = subwarp_sum<32>(acc[r][m]);
                if (lane == 0) C[static_cast<std::size_t>(m) * static_cast<std::size_t>(N) + row] = s;
            }
        }
    }
}

// ---- Q4_P W4A16/W4A32 HFMA2 GEMV (1 lane owns 1 full 32-element block via uint4 LDG.128) ----------------
template <typename ActT, int MC, int R = 2>
__global__ void __launch_bounds__(128, 6)
q4p_hfma2_gemv_kernel(const ActT* __restrict__ A,
                      const uint8_t* __restrict__ qs_base,
                      const uint16_t* __restrict__ d_base,
                      float* __restrict__ C, int N, int K) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * 4 + warp_id) * R;
    if (row0 >= N) return;

    const int nb = K >> 5;
    const uint8_t* qs_r[R];
    const uint16_t* d_r[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        qs_r[r] = (row < N) ? (qs_base + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1)) : nullptr;
        d_r[r]  = (row < N) ? (d_base  + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb)) : nullptr;
    }

    float acc[R][MC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
    }

#pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b = b0 + lane;
        if (b < nb) {
            const int elem_off = b << 5;
            float dw[R];
            uint4 qv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (qs_r[r] != nullptr) {
                    dw[r] = __half2float(__ushort_as_half(__ldg(d_r[r] + b)));
                    qv[r] = __ldg(reinterpret_cast<const uint4*>(qs_r[r] + (static_cast<std::size_t>(b) << 4)));
                } else {
                    dw[r] = 0.0f;
                    qv[r] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                const ActT* ap = A + static_cast<std::size_t>(m) * static_cast<std::size_t>(K) + elem_off;
                __half2 ah_lo[8], ah_hi[8];
                if constexpr (sizeof(ActT) == 4) {
                    const float4* fp = reinterpret_cast<const float4*>(ap);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float4 v_lo = __ldg(fp + i);
                        const float4 v_hi = __ldg(fp + 4 + i);
                        ah_lo[2 * i + 0] = __floats2half2_rn(v_lo.x, v_lo.y);
                        ah_lo[2 * i + 1] = __floats2half2_rn(v_lo.z, v_lo.w);
                        ah_hi[2 * i + 0] = __floats2half2_rn(v_hi.x, v_hi.y);
                        ah_hi[2 * i + 1] = __floats2half2_rn(v_hi.z, v_hi.w);
                    }
                } else {
                    const uint4* hp = reinterpret_cast<const uint4*>(ap);
                    const uint4 h0 = __ldg(hp + 0), h1 = __ldg(hp + 1);
                    const uint4 h2 = __ldg(hp + 2), h3 = __ldg(hp + 3);
                    const __half2* p0 = reinterpret_cast<const __half2*>(&h0);
                    const __half2* p1 = reinterpret_cast<const __half2*>(&h1);
                    const __half2* p2 = reinterpret_cast<const __half2*>(&h2);
                    const __half2* p3 = reinterpret_cast<const __half2*>(&h3);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        ah_lo[i]     = p0[i];
                        ah_lo[i + 4] = p1[i];
                        ah_hi[i]     = p2[i];
                        ah_hi[i + 4] = p3[i];
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (qs_r[r] != nullptr) {
                        __half2 s2 = __float2half2_rn(0.0f);
                        const uint32_t words[4] = {qv[r].x, qv[r].y, qv[r].z, qv[r].w};
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const uint32_t w = words[u];
                            const uint32_t lo_e = w & 0x000F000Fu;
                            const uint32_t lo_o = (w >> 8) & 0x000F000Fu;
                            const uint32_t hi_e = (w >> 4) & 0x000F000Fu;
                            const uint32_t hi_o = (w >> 12) & 0x000F000Fu;
                            // Reorder pairs: (q0, q1) and (q2, q3) match ah[2*u+0]=(a0,a1), ah[2*u+1]=(a2,a3)
                            const uint32_t lo01 = (lo_e & 0xFFFFu) | ((lo_o & 0xFFFFu) << 16);
                            const uint32_t lo23 = (lo_e >> 16)     | (lo_o & 0xFFFF0000u);
                            const uint32_t hi01 = (hi_e & 0xFFFFu) | ((hi_o & 0xFFFFu) << 16);
                            const uint32_t hi23 = (hi_e >> 16)     | (hi_o & 0xFFFF0000u);
                            s2 = __hfma2(ah_lo[2 * u + 0], u4_pair_to_h2(lo01), s2);
                            s2 = __hfma2(ah_lo[2 * u + 1], u4_pair_to_h2(lo23), s2);
                            s2 = __hfma2(ah_hi[2 * u + 0], u4_pair_to_h2(hi01), s2);
                            s2 = __hfma2(ah_hi[2 * u + 1], u4_pair_to_h2(hi23), s2);
                        }
                        const float2 sf = __half22float2(s2);
                        acc[r][m] = fmaf(sf.x + sf.y, dw[r], acc[r][m]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row < N) {
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                const float s = subwarp_sum<32>(acc[r][m]);
                if (lane == 0) C[static_cast<std::size_t>(m) * static_cast<std::size_t>(N) + row] = s;
            }
        }
    }
}

template <typename ActT>
inline bool launch_q8p_hfma2_gemv(const PlanarLayout& L, const void* d_q8p, const ActT* d_A,
                                  float* d_C, int M, cudaStream_t stream) {
    if (!L.valid() || L.elem_bits != 8 || M < 1) return false;
    const auto* base = static_cast<const uint8_t*>(d_q8p);
    const auto* qs = reinterpret_cast<const int8_t*>(base);
    const auto* d  = reinterpret_cast<const uint16_t*>(base + L.qs_bytes);
    const unsigned grid = static_cast<unsigned>((L.N + 7) / 8);
    for (int m = 0; m < M; m += 6) {
        const int nm = (M - m < 6) ? (M - m) : 6;
        const ActT* am = d_A + static_cast<std::size_t>(m) * static_cast<std::size_t>(L.K);
        float* cm = d_C + static_cast<std::size_t>(m) * static_cast<std::size_t>(L.N);
        switch (nm) {
            case 1: q8p_hfma2_gemv_kernel<ActT, 1><<<grid, 128u, 0, stream>>>(am, qs, d, cm, L.N, L.K); break;
            case 2: q8p_hfma2_gemv_kernel<ActT, 2><<<grid, 128u, 0, stream>>>(am, qs, d, cm, L.N, L.K); break;
            case 3: q8p_hfma2_gemv_kernel<ActT, 3><<<grid, 128u, 0, stream>>>(am, qs, d, cm, L.N, L.K); break;
            case 4: q8p_hfma2_gemv_kernel<ActT, 4><<<grid, 128u, 0, stream>>>(am, qs, d, cm, L.N, L.K); break;
            case 5: q8p_hfma2_gemv_kernel<ActT, 5><<<grid, 128u, 0, stream>>>(am, qs, d, cm, L.N, L.K); break;
            default: q8p_hfma2_gemv_kernel<ActT, 6><<<grid, 128u, 0, stream>>>(am, qs, d, cm, L.N, L.K); break;
        }
    }
    return true;
}

template <typename ActT>
inline bool launch_q4p_hfma2_gemv(const PlanarLayout& L, const void* d_q4p, const ActT* d_A,
                                  float* d_C, int M, cudaStream_t stream) {
    if (!L.valid() || L.elem_bits != 4 || M < 1) return false;
    const auto* base = static_cast<const uint8_t*>(d_q4p);
    const auto* qs = base;
    const auto* d  = reinterpret_cast<const uint16_t*>(base + L.qs_bytes);
    const unsigned grid = static_cast<unsigned>((L.N + 7) / 8);
    for (int m = 0; m < M; m += 6) {
        const int nm = (M - m < 6) ? (M - m) : 6;
        const ActT* am = d_A + static_cast<std::size_t>(m) * static_cast<std::size_t>(L.K);
        float* cm = d_C + static_cast<std::size_t>(m) * static_cast<std::size_t>(L.N);
        switch (nm) {
            case 1: q4p_hfma2_gemv_kernel<ActT, 1><<<grid, 128u, 0, stream>>>(am, qs, d, cm, L.N, L.K); break;
            case 2: q4p_hfma2_gemv_kernel<ActT, 2><<<grid, 128u, 0, stream>>>(am, qs, d, cm, L.N, L.K); break;
            case 3: q4p_hfma2_gemv_kernel<ActT, 3><<<grid, 128u, 0, stream>>>(am, qs, d, cm, L.N, L.K); break;
            case 4: q4p_hfma2_gemv_kernel<ActT, 4><<<grid, 128u, 0, stream>>>(am, qs, d, cm, L.N, L.K); break;
            case 5: q4p_hfma2_gemv_kernel<ActT, 5><<<grid, 128u, 0, stream>>>(am, qs, d, cm, L.N, L.K); break;
            default: q4p_hfma2_gemv_kernel<ActT, 6><<<grid, 128u, 0, stream>>>(am, qs, d, cm, L.N, L.K); break;
        }
    }
    return true;
}

// ---- K-tiled Q8_0 [qs | d] GEMV with Q8_1 activations (HFMA2 + bit-exact XMAD, +0 MiB VRAM in-place) ----
// Matches Strata's STRATA_Q8_INPLACE=1 / STRATA_Q8_SM60_HFMA2=1 path: 16B-aligned LDG.128 weight plane,
// XOR-swizzled bank-conflict-free uint4 SMEM staging, and automatic K-tiling <= 32 KB for arbitrary K % 32 == 0.
inline int q8_inplace_tile_b(int nb, int ncols, int tpr) {
    const std::size_t full_bytes = static_cast<std::size_t>(ncols) * static_cast<std::size_t>(nb) * 68u;
    if (full_bytes <= 32768u) return nb;
    const int max_b = static_cast<int>(20480u / (68u * static_cast<std::size_t>(ncols)));
    int tb = (max_b / tpr) * tpr;
    if (tb < tpr) tb = tpr;
    return tb < nb ? tb : nb;
}

inline std::size_t q8_inplace_smem_bytes(int ncols, int tile_b) {
    return static_cast<std::size_t>(ncols) * static_cast<std::size_t>(tile_b) * (64u + sizeof(float));
}

template <int NCOLS, int TPR, typename Q81T>
__launch_bounds__(256, 2)
__global__ void q8_inplace_xmad_kernel(const int8_t* __restrict__ qs,
                                       const __half* __restrict__ dpl,
                                       const Q81T* __restrict__ x,
                                       float* __restrict__ y,
                                       int n_in, int n_out, int tile_b) {
    extern __shared__ int4 p100_q8i_smem[];
    uint4* sx_u4 = reinterpret_cast<uint4*>(p100_q8i_smem);
    const int nb = n_in / 32;
    const std::size_t col_u4 = static_cast<std::size_t>(tile_b) * 4u;
    float* sd = reinterpret_cast<float*>(sx_u4 + static_cast<std::size_t>(NCOLS) * col_u4);

    constexpr int RPB = 256 / TPR;
    const int lane = static_cast<int>(threadIdx.x) % TPR;
    const int rloc = static_cast<int>(threadIdx.x) / TPR;
    const int groups = (n_out + RPB - 1) / RPB;

    auto stage_tile = [&](int b0, int cur_b) {
        for (int idx = static_cast<int>(threadIdx.x); idx < NCOLS * cur_b; idx += 256) {
            const int j = idx / cur_b, lb = idx % cur_b;
            const Q81T* xb = x + static_cast<std::size_t>(j) * nb + (b0 + lb);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(xb->qs);
            uint4* col_dst = sx_u4 + static_cast<std::size_t>(j) * col_u4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v0 = src[2 * i], v1 = src[2 * i + 1];
                col_dst[swz_b32_u4_4(lb, i)] = make_uint4(s8_even_to_s16x2(v0), s8_odd_to_s16x2(v0),
                                                          s8_even_to_s16x2(v1), s8_odd_to_s16x2(v1));
            }
            sd[j * tile_b + lb] = __low2float(xb->ds);
        }
        __syncthreads();
    };

    const bool single_tile = (nb <= tile_b);
    if (single_tile) stage_tile(0, nb);

    for (int g = static_cast<int>(blockIdx.x); g < groups; g += static_cast<int>(gridDim.x)) {
        const int row = g * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

        for (int b0 = 0; b0 < nb; b0 += tile_b) {
            const int cur_b = (b0 + tile_b < nb) ? tile_b : (nb - b0);
            if (!single_tile) stage_tile(b0, cur_b);

            if (row < n_out) {
                const uint4* w4 = reinterpret_cast<const uint4*>(qs + static_cast<std::size_t>(row) * n_in) + static_cast<std::size_t>(b0) * 2u;
                const __half* dr = dpl + static_cast<std::size_t>(row) * nb + b0;
                for (int lb = lane; lb < cur_b; lb += TPR) {
                    const uint4 a = __ldg(w4 + 2 * lb);
                    const uint4 b = __ldg(w4 + 2 * lb + 1);
                    const float dw = __half2float(__ldg(dr + lb));
                    int s[NCOLS];
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) s[j] = 0;
                    const uint32_t words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t w0 = s8_even_to_s16x2(words[2 * i]), w1 = s8_odd_to_s16x2(words[2 * i]);
                        const uint32_t w2 = s8_even_to_s16x2(words[2 * i + 1]), w3 = s8_odd_to_s16x2(words[2 * i + 1]);
                        const int u = swz_b32_u4_4(lb, i);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j)
                            s[j] = xmad4(w0, w1, w2, w3, sx_u4[static_cast<std::size_t>(j) * col_u4 + u], s[j]);
                    }
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j)
                        acc[j] = fmaf(dw * sd[j * tile_b + lb], static_cast<float>(s[j]), acc[j]);
                }
            }
            if (!single_tile) __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float v = subwarp_sum<TPR>(acc[j]);
            if (lane == 0 && row < n_out) y[static_cast<std::size_t>(j) * n_out + row] = v;
        }
    }
}

template <int NCOLS, int TPR, typename Q81T>
__launch_bounds__(256, (NCOLS <= 6 ? 4 : 3))
__global__ void q8_inplace_hfma2_kernel(const int8_t* __restrict__ qs,
                                        const __half* __restrict__ dpl,
                                        const Q81T* __restrict__ x,
                                        float* __restrict__ y,
                                        int n_in, int n_out, int tile_b) {
    extern __shared__ int4 p100_q8i_smem[];
    uint4* sx_u4 = reinterpret_cast<uint4*>(p100_q8i_smem);
    const int nb = n_in / 32;
    const std::size_t col_u4 = static_cast<std::size_t>(tile_b) * 4u;
    float* sd = reinterpret_cast<float*>(sx_u4 + static_cast<std::size_t>(NCOLS) * col_u4);

    constexpr int RPB = 256 / TPR;
    const int lane = static_cast<int>(threadIdx.x) % TPR;
    const int rloc = static_cast<int>(threadIdx.x) / TPR;
    const int groups = (n_out + RPB - 1) / RPB;

    auto stage_tile = [&](int b0, int cur_b) {
        for (int idx = static_cast<int>(threadIdx.x); idx < NCOLS * cur_b; idx += 256) {
            const int j = idx / cur_b, lb = idx % cur_b;
            const Q81T* xb = x + static_cast<std::size_t>(j) * nb + (b0 + lb);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(xb->qs);
            uint4* col_dst = sx_u4 + static_cast<std::size_t>(j) * col_u4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __half2 h0, h1, h2, h3;
                s8x4_to_h2_div128(src[2 * i], h0, h1);
                s8x4_to_h2_div128(src[2 * i + 1], h2, h3);
                col_dst[swz_b32_u4_4(lb, i)] = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
            }
            sd[j * tile_b + lb] = 128.0f * __low2float(xb->ds);
        }
        __syncthreads();
    };

    const bool single_tile = (nb <= tile_b);
    if (single_tile) stage_tile(0, nb);

    for (int g = static_cast<int>(blockIdx.x); g < groups; g += static_cast<int>(gridDim.x)) {
        const int row = g * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

        for (int b0 = 0; b0 < nb; b0 += tile_b) {
            const int cur_b = (b0 + tile_b < nb) ? tile_b : (nb - b0);
            if (!single_tile) stage_tile(b0, cur_b);

            if (row < n_out) {
                const uint4* w4 = reinterpret_cast<const uint4*>(qs + static_cast<std::size_t>(row) * n_in) + static_cast<std::size_t>(b0) * 2u;
                const __half* dr = dpl + static_cast<std::size_t>(row) * nb + b0;
                for (int lb = lane; lb < cur_b; lb += TPR) {
                    const uint4 a = __ldg(w4 + 2 * lb);
                    const uint4 b = __ldg(w4 + 2 * lb + 1);
                    const float dw = __half2float(__ldg(dr + lb));
                    __half2 p0[NCOLS], p1[NCOLS];

                    {
                        __half2 w0, w1, w2, w3;
                        s8x4_to_h2(a.x, w0, w1);
                        s8x4_to_h2(a.y, w2, w3);
                        const int u0 = swz_b32_u4_4(lb, 0);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4 xv = sx_u4[static_cast<std::size_t>(j) * col_u4 + u0];
                            __half2 s = __hmul2(w0, *reinterpret_cast<const __half2*>(&xv.x));
                            s = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), s);
                            s = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), s);
                            p0[j] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), s);
                        }
                    }
                    {
                        __half2 w0, w1, w2, w3;
                        s8x4_to_h2(a.z, w0, w1);
                        s8x4_to_h2(a.w, w2, w3);
                        const int u1 = swz_b32_u4_4(lb, 1);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4 xv = sx_u4[static_cast<std::size_t>(j) * col_u4 + u1];
                            __half2 s = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), p0[j]);
                            s = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), s);
                            s = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), s);
                            p0[j] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), s);
                        }
                    }
                    {
                        __half2 w0, w1, w2, w3;
                        s8x4_to_h2(b.x, w0, w1);
                        s8x4_to_h2(b.y, w2, w3);
                        const int u2 = swz_b32_u4_4(lb, 2);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4 xv = sx_u4[static_cast<std::size_t>(j) * col_u4 + u2];
                            __half2 s = __hmul2(w0, *reinterpret_cast<const __half2*>(&xv.x));
                            s = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), s);
                            s = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), s);
                            p1[j] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), s);
                        }
                    }
                    {
                        __half2 w0, w1, w2, w3;
                        s8x4_to_h2(b.z, w0, w1);
                        s8x4_to_h2(b.w, w2, w3);
                        const int u3 = swz_b32_u4_4(lb, 3);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4 xv = sx_u4[static_cast<std::size_t>(j) * col_u4 + u3];
                            __half2 s = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), p1[j]);
                            s = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), s);
                            s = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), s);
                            p1[j] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), s);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const float2 pf = __half22float2(__hadd2(p0[j], p1[j]));
                        acc[j] = fmaf(dw * sd[j * tile_b + lb], pf.x + pf.y, acc[j]);
                    }
                }
            }
            if (!single_tile) __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float v = subwarp_sum<TPR>(acc[j]);
            if (lane == 0 && row < n_out) y[static_cast<std::size_t>(j) * n_out + row] = v;
        }
    }
}

template <int NCOLS, int TPR, typename Q81T>
inline bool launch_q8_inplace_one(const int8_t* qs, const __half* d, const Q81T* x, float* y,
                                  int n_in, int n_out, bool use_hfma2, int max_grid, cudaStream_t s) {
    const int nb = n_in / 32;
    const int tb = q8_inplace_tile_b(nb, NCOLS, TPR);
    const std::size_t smem = q8_inplace_smem_bytes(NCOLS, tb);
    if (smem > 48u * 1024u) return false;
    constexpr int RPB = 256 / TPR;
    const int groups = (n_out + RPB - 1) / RPB;
    const int grid = (nb <= tb && max_grid > 0 && max_grid < groups) ? max_grid : groups;
    if (use_hfma2)
        q8_inplace_hfma2_kernel<NCOLS, TPR, Q81T><<<static_cast<unsigned>(grid), 256u, smem, s>>>(qs, d, x, y, n_in, n_out, tb);
    else
        q8_inplace_xmad_kernel<NCOLS, TPR, Q81T><<<static_cast<unsigned>(grid), 256u, smem, s>>>(qs, d, x, y, n_in, n_out, tb);
    return true;
}

template <int NCOLS, typename Q81T>
inline bool launch_q8_inplace_cols(const int8_t* qs, const __half* d, const Q81T* x, float* y,
                                   int n_in, int n_out, bool use_hfma2, int max_grid, cudaStream_t s) {
    if (n_out <= 1024)     return launch_q8_inplace_one<NCOLS, 32, Q81T>(qs, d, x, y, n_in, n_out, use_hfma2, max_grid, s);
    else if (n_in >= 1024) return launch_q8_inplace_one<NCOLS, 16, Q81T>(qs, d, x, y, n_in, n_out, use_hfma2, max_grid, s);
    else                   return launch_q8_inplace_one<NCOLS, 8,  Q81T>(qs, d, x, y, n_in, n_out, use_hfma2, max_grid, s);
}

template <typename Q81T>
inline bool launch_q8_inplace_gemv(const int8_t* qs, const __half* d, const Q81T* x, float* y,
                                   int n_in, int n_out, int ncols, bool use_hfma2, int max_grid, cudaStream_t s) {
    if ((n_in % 32) != 0 || n_in < 128 || ncols < 1 || ncols > 8) return false;
    switch (ncols) {
        case 1: return launch_q8_inplace_cols<1, Q81T>(qs, d, x, y, n_in, n_out, use_hfma2, max_grid, s);
        case 2: return launch_q8_inplace_cols<2, Q81T>(qs, d, x, y, n_in, n_out, use_hfma2, max_grid, s);
        case 3: return launch_q8_inplace_cols<3, Q81T>(qs, d, x, y, n_in, n_out, use_hfma2, max_grid, s);
        case 4: return launch_q8_inplace_cols<4, Q81T>(qs, d, x, y, n_in, n_out, use_hfma2, max_grid, s);
        case 5: return launch_q8_inplace_cols<5, Q81T>(qs, d, x, y, n_in, n_out, use_hfma2, max_grid, s);
        case 6: return launch_q8_inplace_cols<6, Q81T>(qs, d, x, y, n_in, n_out, use_hfma2, max_grid, s);
        case 7: return launch_q8_inplace_cols<7, Q81T>(qs, d, x, y, n_in, n_out, use_hfma2, max_grid, s);
        default: return launch_q8_inplace_cols<8, Q81T>(qs, d, x, y, n_in, n_out, use_hfma2, max_grid, s);
    }
}

}  // namespace planar
}  // namespace p100

#endif  // __CUDACC__
