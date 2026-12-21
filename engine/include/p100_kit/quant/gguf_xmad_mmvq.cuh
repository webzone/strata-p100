// p100_kit/quant/gguf_xmad_mmvq.cuh - Bank-conflict-free s16x2 SMEM-staged XMAD GGUF dot & MMVQ kernels for GP100 (sm_60).
//
// Targets Tesla P100 (sm_60): pre-unpacks Q8_1 activations once per CTA into XOR-swizzled int16x2
// shared memory, then runs full-rate 16-bit XMAD (mad.wide.s16) with quarter-block parallelism
// (64 elements/unit on 256-elem K/I-quants) for 0 register spills and high SM occupancy.
// Supports Q8_0 (8), Q4_0 (2), IQ4_NL (20), Q4_K (12), Q5_K (13), Q6_K (14), IQ4_XS (23).
// Adapted with attribution from MIT-licensed ggml/llama.cpp and P100-Strata-Special-Kernels (<= eb3d2e4).
#pragma once

#include "../core/arch.h"
#include "../core/math_intrinsics.h"
#include "../core/warp_ops.h"
#include "gguf_blocks.h"

#if defined(__CUDACC__)

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace p100 {
namespace gguf {

constexpr int kMmvqThreads = 256;          // 8 warp32s
constexpr int kMaxCols = 8;
constexpr std::size_t kMaxSmemBytes = 48u * 1024u;

// Dynamic SMEM layout for `ncols` columns of length `dim` (multiple of 32):
//   sx_u4 : ncols * (dim / 32) * 4 uint4  (64 B per 32-elem block, XOR-swizzled s16x2)
//   sd    : ncols * (dim / 32) floats     (activation block scales)
//   ss16  : ncols * (dim / 16) int16_t    (precomputed 16-element exact integer sums for Q4_0/Q4_K/Q5_K/Q6_K)
inline std::size_t stage_bytes(int ncols, int dim) noexcept {
    const std::size_t nb32 = static_cast<std::size_t>(dim >> 5);
    const std::size_t sz_x = static_cast<std::size_t>(ncols) * nb32 * 4u * sizeof(uint4);
    const std::size_t sz_d = static_cast<std::size_t>(ncols) * nb32 * sizeof(float);
    const std::size_t sz_s = static_cast<std::size_t>(ncols) * (2u * nb32) * sizeof(int16_t);
    return sz_x + sz_d + sz_s;
}

inline int max_cols_for_smem(int dim, std::size_t smem_cap = kMaxSmemBytes) noexcept {
    for (int m = kMaxCols; m >= 1; --m) {
        if (stage_bytes(m, dim) <= smem_cap) return m;
    }
    return 0;
}

static __device__ __forceinline__ void partition_stage_smem(void* smem, int ncols, int dim,
                                                            uint4*& sx_u4, float*& sd, int16_t*& ss16) {
    const std::size_t nb32 = static_cast<std::size_t>(dim >> 5);
    sx_u4 = reinterpret_cast<uint4*>(smem);
    sd    = reinterpret_cast<float*>(sx_u4 + static_cast<std::size_t>(ncols) * nb32 * 4u);
    ss16  = reinterpret_cast<int16_t*>(sd + static_cast<std::size_t>(ncols) * nb32);
}

// Stage one 32-element Q8_1 block into XOR-swizzled s16x2 SMEM slot `(col_idx, blk_idx)` and precompute 16-elem sums.
static __device__ __forceinline__ void stage_q8_1_block(const Q81Block* __restrict__ xb,
                                                        int col_idx, int blk_idx, int nb32,
                                                        uint4* __restrict__ sx_u4, float* __restrict__ sd,
                                                        int16_t* __restrict__ ss16) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(xb->qs);
    uint4* col_dst = sx_u4 + static_cast<std::size_t>(col_idx) * static_cast<std::size_t>(nb32) * 4u;
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t v0 = src[2 * i + 0];
        const uint32_t v1 = src[2 * i + 1];
        const uint32_t e0 = s8_even_to_s16x2(v0), o0 = s8_odd_to_s16x2(v0);
        const uint32_t e1 = s8_even_to_s16x2(v1), o1 = s8_odd_to_s16x2(v1);
        col_dst[swz_b32_u4(blk_idx, i)] = make_uint4(e0, o0, e1, o1);
        const int s8 = xmad2(0x00010001u, e0,
                       xmad2(0x00010001u, o0,
                       xmad2(0x00010001u, e1,
                       xmad2(0x00010001u, o1, 0))));
        if (i < 2) s0 += s8;
        else       s1 += s8;
    }
    const int flat = col_idx * nb32 + blk_idx;
    sd[flat] = __low2float(xb->ds);
    ss16[2 * flat + 0] = static_cast<int16_t>(s0);
    ss16[2 * flat + 1] = static_cast<int16_t>(s1);
}

// Cooperatively stage NCOLS contiguous Q8_1 columns into SMEM across `THREADS` threads.
template <int NCOLS, int THREADS = kMmvqThreads>
static __device__ __forceinline__ void stage_q8_1_contiguous(void* smem, const Q81Block* __restrict__ x, int dim,
                                                             uint4*& sx_u4, float*& sd, int16_t*& ss16) {
    partition_stage_smem(smem, NCOLS, dim, sx_u4, sd, ss16);
    const int nb32 = dim >> 5;
    const int tot = NCOLS * nb32;
    for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += THREADS) {
        const int col = idx / nb32;
        const int blk = idx - col * nb32;
        stage_q8_1_block(x + idx, col, blk, nb32, sx_u4, sd, ss16);
    }
    __syncthreads();
}

static __device__ __forceinline__ uint32_t k4_scale_byte(const uint32_t (&w)[3], int i) {
    return (w[i >> 2] >> (8 * (i & 3))) & 0xFFu;
}

// Decode a single (scale, min) pair j in [0..7] from Q4_K / Q5_K 12-byte packed scales[].
static __device__ __forceinline__ void decode_k4_scale_one(const uint32_t (&w)[3], int j, int& sc, int& mn) {
    if (j < 4) {
        sc = static_cast<int>(k4_scale_byte(w, j) & 63u);
        mn = static_cast<int>(k4_scale_byte(w, j + 4) & 63u);
    } else {
        sc = static_cast<int>((k4_scale_byte(w, j + 4) & 15u) | ((k4_scale_byte(w, j - 4) >> 6) << 4));
        mn = static_cast<int>((k4_scale_byte(w, j + 4) >> 4)  | ((k4_scale_byte(w, j)     >> 6) << 4));
    }
}

// Compute per-lane partial dot products of one GGUF weight row `wrow` against `NCOLS` SMEM-staged Q8_1 columns
// using full-rate GP100 16-bit XMAD and quarter-block parallelism (0 register spills for all NCOLS 1..8).
template <int TYPE, int NCOLS, int TPR>
static __device__ __forceinline__ void row_dot(const uint8_t* __restrict__ wrow,
                                               const uint4* __restrict__ sx_u4,
                                               const float* __restrict__ sd,
                                               const int16_t* __restrict__ ss16,
                                               int dim, int lane, float (&acc)[NCOLS]) {
    const int nb32 = dim >> 5;
    const std::size_t col_u4 = static_cast<std::size_t>(nb32) * 4u;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

    if constexpr (TYPE == kTypeQ8_0) {
        const Q80Block* wr = reinterpret_cast<const Q80Block*>(wrow);
        for (int b = lane; b < nb32; b += TPR) {
            const Q80Block* blk = wr + b;
            const float dw = __half2float(__ldg(&blk->d));
            uint32_t w[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) w[k] = ld32_a2(reinterpret_cast<const uint8_t*>(blk->qs) + 4 * k);
            int s[NCOLS];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) s[j] = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t we0 = s8_even_to_s16x2(w[2 * i + 0]), wo0 = s8_odd_to_s16x2(w[2 * i + 0]);
                const uint32_t we1 = s8_even_to_s16x2(w[2 * i + 1]), wo1 = s8_odd_to_s16x2(w[2 * i + 1]);
                const int u = swz_b32_u4(b, i);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    s[j] = xmad4(we0, wo0, we1, wo1, sx_u4[static_cast<std::size_t>(j) * col_u4 + u], s[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                acc[j] = fmaf(dw * sd[j * nb32 + b], static_cast<float>(s[j]), acc[j]);
            }
        }
    } else if constexpr (TYPE == kTypeQ4_0) {
        const Q40Block* wr = reinterpret_cast<const Q40Block*>(wrow);
        for (int b = lane; b < nb32; b += TPR) {
            const Q40Block* blk = wr + b;
            const float dw = __half2float(__ldg(&blk->d));
            const uint32_t q0 = ld32_a2(blk->qs +  0), q1 = ld32_a2(blk->qs +  4);
            const uint32_t q2 = ld32_a2(blk->qs +  8), q3 = ld32_a2(blk->qs + 12);
            int s[NCOLS];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) s[j] = 0;
            {
                const uint32_t le0 = q0 & 0x000F000Fu, lo0 = (q0 >> 8) & 0x000F000Fu;
                const uint32_t le1 = q1 & 0x000F000Fu, lo1 = (q1 >> 8) & 0x000F000Fu;
                const uint32_t he0 = (q0 >> 4) & 0x000F000Fu, ho0 = (q0 >> 12) & 0x000F000Fu;
                const uint32_t he1 = (q1 >> 4) & 0x000F000Fu, ho1 = (q1 >> 12) & 0x000F000Fu;
                const int u0 = swz_b32_u4(b, 0), u2 = swz_b32_u4(b, 2);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const uint4* col = sx_u4 + static_cast<std::size_t>(j) * col_u4;
                    s[j] = xmad4(le0, lo0, le1, lo1, col[u0], s[j]);
                    s[j] = xmad4(he0, ho0, he1, ho1, col[u2], s[j]);
                }
            }
            {
                const uint32_t le2 = q2 & 0x000F000Fu, lo2 = (q2 >> 8) & 0x000F000Fu;
                const uint32_t le3 = q3 & 0x000F000Fu, lo3 = (q3 >> 8) & 0x000F000Fu;
                const uint32_t he2 = (q2 >> 4) & 0x000F000Fu, ho2 = (q2 >> 12) & 0x000F000Fu;
                const uint32_t he3 = (q3 >> 4) & 0x000F000Fu, ho3 = (q3 >> 12) & 0x000F000Fu;
                const int u1 = swz_b32_u4(b, 1), u3 = swz_b32_u4(b, 3);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const uint4* col = sx_u4 + static_cast<std::size_t>(j) * col_u4;
                    s[j] = xmad4(le2, lo2, le3, lo3, col[u1], s[j]);
                    s[j] = xmad4(he2, ho2, he3, ho3, col[u3], s[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int bidx = j * nb32 + b;
                const int xsum = static_cast<int>(ss16[2 * bidx]) + static_cast<int>(ss16[2 * bidx + 1]);
                acc[j] = fmaf(dw * sd[bidx], static_cast<float>(s[j] - 8 * xsum), acc[j]);
            }
        }
    } else if constexpr (TYPE == kTypeIQ4_NL) {
        const IQ4NLBlock* wr = reinterpret_cast<const IQ4NLBlock*>(wrow);
        for (int b = lane; b < nb32; b += TPR) {
            const IQ4NLBlock* blk = wr + b;
            const float dw = __half2float(__ldg(&blk->d));
            const uint32_t q[4] = {
                ld32_a2(blk->qs + 0), ld32_a2(blk->qs + 4),
                ld32_a2(blk->qs + 8), ld32_a2(blk->qs + 12)
            };
            int s[NCOLS];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) s[j] = 0;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint32_t t0a, t1a, t0b, t1b;
                iq4nl_lut8_prmt(q[2 * p + 0], t0a, t1a);
                iq4nl_lut8_prmt(q[2 * p + 1], t0b, t1b);
                const uint32_t le0 = prmt(t0a, t1a, 0xC480u), lo0 = prmt(t0a, t1a, 0xE6A2u);
                const uint32_t le1 = prmt(t0b, t1b, 0xC480u), lo1 = prmt(t0b, t1b, 0xE6A2u);
                const uint32_t he0 = prmt(t0a, t1a, 0xD591u), ho0 = prmt(t0a, t1a, 0xF7B3u);
                const uint32_t he1 = prmt(t0b, t1b, 0xD591u), ho1 = prmt(t0b, t1b, 0xF7B3u);
                const int u_lo = swz_b32_u4(b, p);
                const int u_hi = swz_b32_u4(b, p + 2);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const uint4* col = sx_u4 + static_cast<std::size_t>(j) * col_u4;
                    s[j] = xmad4(le0, lo0, le1, lo1, col[u_lo], s[j]);
                    s[j] = xmad4(he0, ho0, he1, ho1, col[u_hi], s[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                acc[j] = fmaf(dw * sd[j * nb32 + b], static_cast<float>(s[j]), acc[j]);
            }
        }
    } else if constexpr (TYPE == kTypeQ4_K) {
        const int nunits = (dim >> 8) * 4;   // 4 quarter-blocks (64 elems) per 256-elem Q4_K block
        const Q4KBlock* wr = reinterpret_cast<const Q4KBlock*>(wrow);
        for (int lu = lane; lu < nunits; lu += TPR) {
            const int b = lu >> 2;
            const int c = lu & 3;
            const Q4KBlock* blk = wr + b;
            const float2 dm = __half22float2(__ldg(&blk->dm));
            const uint32_t sw[3] = {
                ld32_a2(blk->scales + 0), ld32_a2(blk->scales + 4), ld32_a2(blk->scales + 8)
            };
            const int sb0 = 2 * c, sb1 = 2 * c + 1;
            int sc0, mn0, sc1, mn1;
            decode_k4_scale_one(sw, sb0, sc0, mn0);
            decode_k4_scale_one(sw, sb1, sc1, mn1);

            uint32_t q[8];
            load32_a16(blk->qs + 32 * c, q);
            const int blk0 = b * 8 + sb0;
            const int blk1 = b * 8 + sb1;

            int d[NCOLS];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) d[j] = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t qa = q[2 * i + 0], qb = q[2 * i + 1];
                const uint32_t le0 = qa & 0x000F000Fu, lo0 = (qa >> 8) & 0x000F000Fu;
                const uint32_t le1 = qb & 0x000F000Fu, lo1 = (qb >> 8) & 0x000F000Fu;
                const int u0 = swz_b32_u4(blk0, i);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    d[j] = xmad4(le0, lo0, le1, lo1, sx_u4[static_cast<std::size_t>(j) * col_u4 + u0], d[j]);
                }
            }
            const float d_sc0 = dm.x * static_cast<float>(sc0);
            const float m_mn0 = -dm.y * static_cast<float>(mn0);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int b0 = j * nb32 + blk0;
                const float xd0 = sd[b0];
                const int s0 = static_cast<int>(ss16[2 * b0]) + static_cast<int>(ss16[2 * b0 + 1]);
                acc[j] = fmaf(xd0, fmaf(d_sc0, static_cast<float>(d[j]), m_mn0 * static_cast<float>(s0)), acc[j]);
                d[j] = 0;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t qa = q[2 * i + 0], qb = q[2 * i + 1];
                const uint32_t he0 = (qa >> 4) & 0x000F000Fu, ho0 = (qa >> 12) & 0x000F000Fu;
                const uint32_t he1 = (qb >> 4) & 0x000F000Fu, ho1 = (qb >> 12) & 0x000F000Fu;
                const int u1 = swz_b32_u4(blk1, i);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    d[j] = xmad4(he0, ho0, he1, ho1, sx_u4[static_cast<std::size_t>(j) * col_u4 + u1], d[j]);
                }
            }
            const float d_sc1 = dm.x * static_cast<float>(sc1);
            const float m_mn1 = -dm.y * static_cast<float>(mn1);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int b1 = j * nb32 + blk1;
                const float xd1 = sd[b1];
                const int s1 = static_cast<int>(ss16[2 * b1]) + static_cast<int>(ss16[2 * b1 + 1]);
                acc[j] = fmaf(xd1, fmaf(d_sc1, static_cast<float>(d[j]), m_mn1 * static_cast<float>(s1)), acc[j]);
            }
        }
    } else if constexpr (TYPE == kTypeQ5_K) {
        const int nunits = (dim >> 8) * 4;
        const Q5KBlock* wr = reinterpret_cast<const Q5KBlock*>(wrow);
        for (int lu = lane; lu < nunits; lu += TPR) {
            const int b = lu >> 2;
            const int c = lu & 3;
            const Q5KBlock* blk = wr + b;
            const float2 dm = __half22float2(__ldg(&blk->dm));
            const uint32_t sw[3] = {
                ld32_a2(blk->scales + 0), ld32_a2(blk->scales + 4), ld32_a2(blk->scales + 8)
            };
            const int sb0 = 2 * c, sb1 = 2 * c + 1;
            int sc0, mn0, sc1, mn1;
            decode_k4_scale_one(sw, sb0, sc0, mn0);
            decode_k4_scale_one(sw, sb1, sc1, mn1);

            uint32_t q[8], qh[8];
            load32_a16(blk->qs + 32 * c, q);
            load32_a16(blk->qh, qh);
            const int blk0 = b * 8 + sb0;
            const int blk1 = b * 8 + sb1;

            int d[NCOLS];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) d[j] = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t qa = q[2 * i + 0], qb = q[2 * i + 1];
                const uint32_t ha = qh[2 * i + 0], hb = qh[2 * i + 1];
                const uint32_t le0 = (qa & 0x000F000Fu) | (((ha >> sb0) & 0x00010001u) << 4);
                const uint32_t lo0 = ((qa >> 8) & 0x000F000Fu) | (((ha >> (sb0 + 8)) & 0x00010001u) << 4);
                const uint32_t le1 = (qb & 0x000F000Fu) | (((hb >> sb0) & 0x00010001u) << 4);
                const uint32_t lo1 = ((qb >> 8) & 0x000F000Fu) | (((hb >> (sb0 + 8)) & 0x00010001u) << 4);
                const int u0 = swz_b32_u4(blk0, i);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    d[j] = xmad4(le0, lo0, le1, lo1, sx_u4[static_cast<std::size_t>(j) * col_u4 + u0], d[j]);
                }
            }
            const float d_sc0 = dm.x * static_cast<float>(sc0);
            const float m_mn0 = -dm.y * static_cast<float>(mn0);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int b0 = j * nb32 + blk0;
                const float xd0 = sd[b0];
                const int s0 = static_cast<int>(ss16[2 * b0]) + static_cast<int>(ss16[2 * b0 + 1]);
                acc[j] = fmaf(xd0, fmaf(d_sc0, static_cast<float>(d[j]), m_mn0 * static_cast<float>(s0)), acc[j]);
                d[j] = 0;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t qa = q[2 * i + 0], qb = q[2 * i + 1];
                const uint32_t ha = qh[2 * i + 0], hb = qh[2 * i + 1];
                const uint32_t he0 = ((qa >> 4) & 0x000F000Fu) | (((ha >> sb1) & 0x00010001u) << 4);
                const uint32_t ho0 = ((qa >> 12) & 0x000F000Fu) | (((ha >> (sb1 + 8)) & 0x00010001u) << 4);
                const uint32_t he1 = ((qb >> 4) & 0x000F000Fu) | (((hb >> sb1) & 0x00010001u) << 4);
                const uint32_t ho1 = ((qb >> 12) & 0x000F000Fu) | (((hb >> (sb1 + 8)) & 0x00010001u) << 4);
                const int u1 = swz_b32_u4(blk1, i);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    d[j] = xmad4(he0, ho0, he1, ho1, sx_u4[static_cast<std::size_t>(j) * col_u4 + u1], d[j]);
                }
            }
            const float d_sc1 = dm.x * static_cast<float>(sc1);
            const float m_mn1 = -dm.y * static_cast<float>(mn1);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int b1 = j * nb32 + blk1;
                const float xd1 = sd[b1];
                const int s1 = static_cast<int>(ss16[2 * b1]) + static_cast<int>(ss16[2 * b1 + 1]);
                acc[j] = fmaf(xd1, fmaf(d_sc1, static_cast<float>(d[j]), m_mn1 * static_cast<float>(s1)), acc[j]);
            }
        }
    } else if constexpr (TYPE == kTypeQ6_K) {
        // Quarter-unit parallelism: each quarter q in [0..3] handles half n = q>>1 and pair p = q&1
        // (sub-blocks bbase + p [low nibs] and bbase + p + 2 [high nibs], 64 elements total).
        // Single NCOLS int accumulator reused sequentially -> 0 register spills even at NCOLS = 8!
        const int nunits = (dim >> 8) * 4;
        const Q6KBlock* wr = reinterpret_cast<const Q6KBlock*>(wrow);
        for (int lu = lane; lu < nunits; lu += TPR) {
            const int b = lu >> 2;
            const int q = lu & 3;
            const int n = q >> 1;
            const int p = q & 1;
            const Q6KBlock* blk = wr + b;
            const float dw = __half2float(__ldg(&blk->d));
            uint32_t ql[8], qh[8];
            load32_a2_funnel(blk->ql + 64 * n + 32 * p, ql);
            load32_a2_funnel(blk->qh + 32 * n,          qh);
            const int8_t* sc = blk->scales + 8 * n + 2 * p;
            const int blk_a = b * 8 + 4 * n + p;
            const int blk_b = blk_a + 2;
            const int sh_a = 2 * p;       // bits 0..1 (p=0) or 2..3 (p=1)
            const int sh_b = 2 * p + 4;   // bits 4..5 (p=0) or 6..7 (p=1)

#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float dsa = dw * static_cast<float>(__ldg(sc + h));
                const float dsb = dw * static_cast<float>(__ldg(sc + 4 + h));
                int d[NCOLS];
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) d[j] = 0;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k0 = 4 * h + 2 * sub;
                    const uint32_t la0 = ql[k0], la1 = ql[k0 + 1];
                    const uint32_t ha0 = qh[k0], ha1 = qh[k0 + 1];
                    const uint32_t w0 = (la0 & 0x000F000Fu) | (((ha0 >> sh_a) & 0x00030003u) << 4);
                    const uint32_t w1 = ((la0 >> 8) & 0x000F000Fu) | (((ha0 >> (sh_a + 8)) & 0x00030003u) << 4);
                    const uint32_t w2 = (la1 & 0x000F000Fu) | (((ha1 >> sh_a) & 0x00030003u) << 4);
                    const uint32_t w3 = ((la1 >> 8) & 0x000F000Fu) | (((ha1 >> (sh_a + 8)) & 0x00030003u) << 4);
                    const int ua = swz_b32_u4(blk_a, 2 * h + sub);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        d[j] = xmad4(w0, w1, w2, w3, sx_u4[static_cast<std::size_t>(j) * col_u4 + ua], d[j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int ja = j * nb32 + blk_a;
                    const int ra = d[j] - (static_cast<int>(ss16[2 * ja + h]) << 5);
                    acc[j] = fmaf(dsa * sd[ja], static_cast<float>(ra), acc[j]);
                    d[j] = 0;
                }
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k0 = 4 * h + 2 * sub;
                    const uint32_t la0 = ql[k0], la1 = ql[k0 + 1];
                    const uint32_t ha0 = qh[k0], ha1 = qh[k0 + 1];
                    const uint32_t w0 = ((la0 >> 4) & 0x000F000Fu) | (((ha0 >> sh_b) & 0x00030003u) << 4);
                    const uint32_t w1 = ((la0 >> 12) & 0x000F000Fu) | (((ha0 >> (sh_b + 8)) & 0x00030003u) << 4);
                    const uint32_t w2 = ((la1 >> 4) & 0x000F000Fu) | (((ha1 >> sh_b) & 0x00030003u) << 4);
                    const uint32_t w3 = ((la1 >> 12) & 0x000F000Fu) | (((ha1 >> (sh_b + 8)) & 0x00030003u) << 4);
                    const int ub = swz_b32_u4(blk_b, 2 * h + sub);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        d[j] = xmad4(w0, w1, w2, w3, sx_u4[static_cast<std::size_t>(j) * col_u4 + ub], d[j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int jb = j * nb32 + blk_b;
                    const int rb = d[j] - (static_cast<int>(ss16[2 * jb + h]) << 5);
                    acc[j] = fmaf(dsb * sd[jb], static_cast<float>(rb), acc[j]);
                }
            }
        }
    } else if constexpr (TYPE == kTypeIQ4_XS) {
        const int nunits = (dim >> 8) * 4;   // 2 subblocks (64 elems) per quarter
        const IQ4XSBlock* wr = reinterpret_cast<const IQ4XSBlock*>(wrow);
        for (int lu = lane; lu < nunits; lu += TPR) {
            const int b = lu >> 2;
            const int q = lu & 3;
            const IQ4XSBlock* blk = wr + b;
            const float dw = __half2float(__ldg(&blk->d));
            const uint32_t sh = static_cast<uint32_t>(__ldg(&blk->scales_h));
            const uint32_t sl = ld32_a2(blk->scales_l);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int sb = 2 * q + k;
                const int ls = static_cast<int>(((sl >> (4 * sb)) & 0xFu) | (((sh >> (2 * sb)) & 3u) << 4)) - 32;
                const uint8_t* qp = blk->qs + 16 * sb;
                const uint32_t wq[4] = {
                    ld32_a2(qp + 0), ld32_a2(qp + 4),
                    ld32_a2(qp + 8), ld32_a2(qp + 12)
                };
                const int blk_idx = b * 8 + sb;
                int s[NCOLS];
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) s[j] = 0;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    uint32_t t0a, t1a, t0b, t1b;
                    iq4nl_lut8_prmt(wq[2 * p + 0], t0a, t1a);
                    iq4nl_lut8_prmt(wq[2 * p + 1], t0b, t1b);
                    const uint32_t le0 = prmt(t0a, t1a, 0xC480u), lo0 = prmt(t0a, t1a, 0xE6A2u);
                    const uint32_t le1 = prmt(t0b, t1b, 0xC480u), lo1 = prmt(t0b, t1b, 0xE6A2u);
                    const uint32_t he0 = prmt(t0a, t1a, 0xD591u), ho0 = prmt(t0a, t1a, 0xF7B3u);
                    const uint32_t he1 = prmt(t0b, t1b, 0xD591u), ho1 = prmt(t0b, t1b, 0xF7B3u);
                    const int u_lo = swz_b32_u4(blk_idx, p);
                    const int u_hi = swz_b32_u4(blk_idx, p + 2);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const uint4* col = sx_u4 + static_cast<std::size_t>(j) * col_u4;
                        s[j] = xmad4(le0, lo0, le1, lo1, col[u_lo], s[j]);
                        s[j] = xmad4(he0, ho0, he1, ho1, col[u_hi], s[j]);
                    }
                }
                const float dl = dw * static_cast<float>(ls);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    acc[j] = fmaf(dl * sd[j * nb32 + blk_idx], static_cast<float>(s[j]), acc[j]);
                }
            }
        }
    }
}

// Persistent grid-stride dense MMVQ kernel: Y[j, row] = dot(W[row, :], X[j, :]), j in [0..NCOLS).
template <int TYPE, int NCOLS, int TPR>
__global__ void __launch_bounds__(kMmvqThreads, 2)
mmvq_xmad_kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x,
                 float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ int4 p100_gguf_smem[];
    uint4* sx_u4;
    float* sd;
    int16_t* ss16;
    stage_q8_1_contiguous<NCOLS, kMmvqThreads>(p100_gguf_smem, x, n_in, sx_u4, sd, ss16);

    constexpr int RPB = kMmvqThreads / TPR;
    const int lane = static_cast<int>(threadIdx.x) & (TPR - 1);
    const int rloc = static_cast<int>(threadIdx.x) / TPR;
    const int groups = (n_out + RPB - 1) / RPB;
    const std::size_t rb = row_bytes(TYPE, n_in);

    for (int g = static_cast<int>(blockIdx.x); g < groups; g += static_cast<int>(gridDim.x)) {
        const int row = g * RPB + rloc;
        float acc[NCOLS];
        if (row < n_out) {
            row_dot<TYPE, NCOLS, TPR>(w + static_cast<std::size_t>(row) * rb, sx_u4, sd, ss16, n_in, lane, acc);
        } else {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float v = subwarp_sum<TPR>(acc[j]);
            if (lane == 0 && row < n_out) y[static_cast<std::size_t>(j) * n_out + row] = v;
        }
    }
}

template <int TYPE, int NCOLS, int TPR>
inline void launch_mmvq_fixed(const void* w, const Q81Block* x, float* y, int n_in, int n_out,
                              int max_ctas, cudaStream_t stream) {
    const std::size_t smem = stage_bytes(NCOLS, n_in);
    constexpr int RPB = kMmvqThreads / TPR;
    const int groups = (n_out + RPB - 1) / RPB;
    const int grid = (std::min)(groups, max_ctas > 0 ? max_ctas : groups);
    mmvq_xmad_kernel<TYPE, NCOLS, TPR><<<static_cast<unsigned>(grid), kMmvqThreads, smem, stream>>>(
        static_cast<const uint8_t*>(w), x, y, n_in, n_out);
}

template <int TYPE, int NCOLS>
inline void launch_mmvq_pick_tpr(const void* w, const Q81Block* x, float* y, int n_in, int n_out,
                                 int max_ctas, cudaStream_t stream) {
    if (n_in >= 2048) launch_mmvq_fixed<TYPE, NCOLS, 16>(w, x, y, n_in, n_out, max_ctas, stream);
    else launch_mmvq_fixed<TYPE, NCOLS, 8>(w, x, y, n_in, n_out, max_ctas, stream);
}

// Standalone entry point for any GGUF engine. Splits `ncols` into SMEM-fitting tiles automatically.
template <int TYPE>
inline bool launch_mmvq(const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                        int max_ctas, cudaStream_t stream) {
    if (ncols < 1 || n_out < 1) return false;
    constexpr int kDiv = (TYPE == kTypeQ8_0 || TYPE == kTypeQ4_0 || TYPE == kTypeIQ4_NL) ? 32 : 256;
    if (n_in < kDiv || (n_in % kDiv) != 0) return false;
    const int mc = max_cols_for_smem(n_in);
    if (mc <= 0) return false;
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const std::size_t col_blocks = static_cast<std::size_t>(n_in >> 5);
    for (int j = 0; j < ncols; j += mc) {
        const int nj = (ncols - j < mc) ? (ncols - j) : mc;
        const Q81Block* xj = x + static_cast<std::size_t>(j) * col_blocks;
        float* yj = y + static_cast<std::size_t>(j) * static_cast<std::size_t>(n_out);
        switch (nj) {
            case 1: launch_mmvq_pick_tpr<TYPE, 1>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
            case 2: launch_mmvq_pick_tpr<TYPE, 2>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
            case 3: launch_mmvq_pick_tpr<TYPE, 3>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
            case 4: launch_mmvq_pick_tpr<TYPE, 4>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
            case 5: launch_mmvq_pick_tpr<TYPE, 5>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
            case 6: launch_mmvq_pick_tpr<TYPE, 6>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
            case 7: launch_mmvq_pick_tpr<TYPE, 7>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
            default: launch_mmvq_pick_tpr<TYPE, 8>(w, xj, yj, n_in, n_out, max_ctas, stream); break;
        }
    }
    return true;
}

}  // namespace gguf
}  // namespace p100

#endif  // __CUDACC__
