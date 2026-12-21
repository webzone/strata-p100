// p100_kit/quant/df2_q4_hfma2_gemm.cuh - GP100 (sm_60) small-batch (ncols <= 8) Q4_0 HFMA2 & XMAD GEMM primitives.
//
// Designed for speculative drafters (DFlash2, MTP) and small-M W4A8 linear projections on Pascal GP100:
//   - Cooperative CTA staging of up to 8 Q8_1 activation columns once per 512-K step into bank-conflict-free SMEM.
//   - HFMA2 mode: IEEE-754 bit-packing of Q4_0 nibbles ((0x6400|q) - 1032.0h) and Q8_1 activations
//     ((0x4800|(x^0x80)) - 9.0h = x/128) executes 8 native __hfma2 ops per 16 elements with FP32 outer accumulation.
//   - XMAD mode: bit-exact integer dot using s16x2 staging and full-rate mad.wide.s16 with precomputed xsum.
// Adapted with attribution from MIT-licensed P100-Strata-Special-Kernels (<= eb3d2e4).
#pragma once

#include "../core/math_intrinsics.h"
#include "../core/warp_ops.h"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace p100 {
namespace df2 {

// Stage one 16-byte activation slice `x` (4x int32 = 16 int8s) into two uint4s of __half2 (x / 128.0).
static __device__ __forceinline__ void stage_s8x16_to_h2_div128(int4 x, uint4& p0, uint4& p1) {
    const uint32_t ux0 = static_cast<uint32_t>(x.x) ^ 0x80808080u;
    const uint32_t ux1 = static_cast<uint32_t>(x.y) ^ 0x80808080u;
    const uint32_t ux2 = static_cast<uint32_t>(x.z) ^ 0x80808080u;
    const uint32_t ux3 = static_cast<uint32_t>(x.w) ^ 0x80808080u;
    const __half2 h0 = s8_pair_to_h2_div128(ux0 & 0x00FF00FFu);
    const __half2 h1 = s8_pair_to_h2_div128((ux0 >> 8) & 0x00FF00FFu);
    const __half2 h2 = s8_pair_to_h2_div128(ux1 & 0x00FF00FFu);
    const __half2 h3 = s8_pair_to_h2_div128((ux1 >> 8) & 0x00FF00FFu);
    const __half2 h4 = s8_pair_to_h2_div128(ux2 & 0x00FF00FFu);
    const __half2 h5 = s8_pair_to_h2_div128((ux2 >> 8) & 0x00FF00FFu);
    const __half2 h6 = s8_pair_to_h2_div128(ux3 & 0x00FF00FFu);
    const __half2 h7 = s8_pair_to_h2_div128((ux3 >> 8) & 0x00FF00FFu);
    p0.x = *reinterpret_cast<const uint32_t*>(&h0);
    p0.y = *reinterpret_cast<const uint32_t*>(&h1);
    p0.z = *reinterpret_cast<const uint32_t*>(&h2);
    p0.w = *reinterpret_cast<const uint32_t*>(&h3);
    p1.x = *reinterpret_cast<const uint32_t*>(&h4);
    p1.y = *reinterpret_cast<const uint32_t*>(&h5);
    p1.z = *reinterpret_cast<const uint32_t*>(&h6);
    p1.w = *reinterpret_cast<const uint32_t*>(&h7);
}

// Stage one 16-byte activation slice `x` into two uint4s of s16x2 and return its int32 sum of 16 bytes.
static __device__ __forceinline__ int stage_s8x16_to_s16x2(int4 x, uint4& p0, uint4& p1) {
    const uint32_t x0e = s8_even_to_s16x2(static_cast<uint32_t>(x.x));
    const uint32_t x0o = s8_odd_to_s16x2(static_cast<uint32_t>(x.x));
    const uint32_t x1e = s8_even_to_s16x2(static_cast<uint32_t>(x.y));
    const uint32_t x1o = s8_odd_to_s16x2(static_cast<uint32_t>(x.y));
    const uint32_t x2e = s8_even_to_s16x2(static_cast<uint32_t>(x.z));
    const uint32_t x2o = s8_odd_to_s16x2(static_cast<uint32_t>(x.z));
    const uint32_t x3e = s8_even_to_s16x2(static_cast<uint32_t>(x.w));
    const uint32_t x3o = s8_odd_to_s16x2(static_cast<uint32_t>(x.w));
    p0 = make_uint4(x0e, x0o, x1e, x1o);
    p1 = make_uint4(x2e, x2o, x3e, x3o);
    int xs = xmad2(0x00010001u, x0e, xmad2(0x00010001u, x0o, 0));
    xs = xmad2(0x00010001u, x1e, xmad2(0x00010001u, x1o, xs));
    xs = xmad2(0x00010001u, x2e, xmad2(0x00010001u, x2o, xs));
    xs = xmad2(0x00010001u, x3e, xmad2(0x00010001u, x3o, xs));
    return xs;
}

// Unpack 8 bytes (16 packed u4 nibbles in DFlash2/tiled-Q4_0 layout) into 8 __half2 values (q - 8).
static __device__ __forceinline__ void unpack_q4_u2_to_h2(uint2 raw, __half2 (&w)[8]) {
    w[0] = u4_pair_to_h2(raw.x & 0x000F000Fu);
    w[1] = u4_pair_to_h2((raw.x >> 8) & 0x000F000Fu);
    w[2] = u4_pair_to_h2((raw.x >> 4) & 0x000F000Fu);
    w[3] = u4_pair_to_h2((raw.x >> 12) & 0x000F000Fu);
    w[4] = u4_pair_to_h2(raw.y & 0x000F000Fu);
    w[5] = u4_pair_to_h2((raw.y >> 8) & 0x000F000Fu);
    w[6] = u4_pair_to_h2((raw.y >> 4) & 0x000F000Fu);
    w[7] = u4_pair_to_h2((raw.y >> 12) & 0x000F000Fu);
}

// Unpack 8 bytes (16 packed u4 nibbles) into 8 u16x2 masks (unsigned 0..15) for xmad2.
static __device__ __forceinline__ void unpack_q4_u2_to_u16x2(uint2 raw, uint32_t (&w)[8]) {
    w[0] = raw.x & 0x000F000Fu;
    w[1] = (raw.x >> 8) & 0x000F000Fu;
    w[2] = (raw.x >> 4) & 0x000F000Fu;
    w[3] = (raw.x >> 12) & 0x000F000Fu;
    w[4] = raw.y & 0x000F000Fu;
    w[5] = (raw.y >> 8) & 0x000F000Fu;
    w[6] = (raw.y >> 4) & 0x000F000Fu;
    w[7] = (raw.y >> 12) & 0x000F000Fu;
}

// 16-element HFMA2 dot between unpacked Q4_0 weights and staged div-128 __half2 activations -> scalar float.
static __device__ __forceinline__ float dot16_q4_hfma2(const __half2 (&w)[8], uint4 p0, uint4 p1) {
    const __half2* h0 = reinterpret_cast<const __half2*>(&p0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&p1);
    __half2 sum = __hmul2(w[0], h0[0]);
    sum = __hfma2(w[1], h0[1], sum);
    sum = __hfma2(w[2], h0[2], sum);
    sum = __hfma2(w[3], h0[3], sum);
    sum = __hfma2(w[4], h1[0], sum);
    sum = __hfma2(w[5], h1[1], sum);
    sum = __hfma2(w[6], h1[2], sum);
    sum = __hfma2(w[7], h1[3], sum);
    const float2 sf = __half22float2(sum);
    return sf.x + sf.y;
}

// 16-element bit-exact XMAD dot between unpacked Q4_0 weights and staged s16x2 activations -> int32 (before -8*xsum).
static __device__ __forceinline__ int dot16_q4_xmad(const uint32_t (&w)[8], uint4 v0, uint4 v1) {
    int isum = xmad2(w[0], v0.x, xmad2(w[1], v0.y, 0));
    isum = xmad2(w[2], v0.z, xmad2(w[3], v0.w, isum));
    isum = xmad2(w[4], v1.x, xmad2(w[5], v1.y, isum));
    isum = xmad2(w[6], v1.z, xmad2(w[7], v1.w, isum));
    return isum;
}

// Standalone single-matrix small-batch Q4_0 HFMA2 GEMM (DFlash2 8-row-tiled Q4_0 layout:
// q layout is [row_group/8][step/16][8 rows][16 half-blocks x 8B], d is [row_group/8][step/16][8 rows][16 halfs]).
template <int WARPS, int R, bool FULL8, bool USE_HFMA2>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 8 ? 4 : 6)
q4_smallbatch_gemm_kernel(const uint8_t* __restrict__ q_tiled,
                          const __half* __restrict__ d_tiled,
                          const int8_t* __restrict__ xq,
                          const float* __restrict__ xd,
                          float* __restrict__ out,
                          int n_in, int n_out, int ncols) {
    constexpr int SUBS = 8 / R;
    __shared__ __align__(16) uint4 sx0[8][32];
    __shared__ __align__(16) uint4 sx1[8][32];
    __shared__ int sxsum[USE_HFMA2 ? 1 : 8][32];
    __shared__ float sxd[8][16];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wi = static_cast<int>(blockIdx.x) * WARPS + warp;
    const int row_g = (wi / SUBS) * 8;
    const int sub = wi % SUBS;
    if (row_g >= n_out) return;

    const int nb = n_in / 32;
    const int steps = nb / 16;
    const uint2* wq = reinterpret_cast<const uint2*>(q_tiled + static_cast<std::size_t>(row_g) * (n_in / 2))
                      + lane + sub * R * 32;
    const __half* wd = d_tiled + static_cast<std::size_t>(row_g) * nb + (lane >> 1) + sub * R * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    const int nc_lim = FULL8 ? 8 : ncols;

    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
    }

#pragma unroll 1
    for (int st = 0; st < steps; ++st) {
        for (int tc = warp; tc < nc_lim; tc += WARPS) {
            const int4 x = __ldg(xv + static_cast<std::size_t>(tc) * (n_in / 16) + st * 32);
            if constexpr (USE_HFMA2) {
                uint4 p0, p1;
                stage_s8x16_to_h2_div128(x, p0, p1);
                sx0[tc][lane] = p0;
                sx1[tc][lane] = p1;
                if ((lane & 1) == 0) sxd[tc][lane >> 1] = 128.0f * __ldg(xd + static_cast<std::size_t>(tc) * nb + st * 16 + (lane >> 1));
            } else {
                uint4 p0, p1;
                sxsum[tc][lane] = stage_s8x16_to_s16x2(x, p0, p1);
                sx0[tc][lane] = p0;
                sx1[tc][lane] = p1;
                if ((lane & 1) == 0) sxd[tc][lane >> 1] = __ldg(xd + static_cast<std::size_t>(tc) * nb + st * 16 + (lane >> 1));
            }
        }
        float dw[R];
        __half2 wh[R][8];
        uint32_t wu[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = __ldg(wq + static_cast<std::size_t>(st) * 256 + r * 32);
            dw[r] = __half2float(__ldg(wd + static_cast<std::size_t>(st) * 128 + r * 16));
            if constexpr (USE_HFMA2) unpack_q4_u2_to_h2(raw, wh[r]);
            else                     unpack_q4_u2_to_u16x2(raw, wu[r]);
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if constexpr (!FULL8) {
                if (c >= ncols) break;
            }
            const uint4 v0 = sx0[c][lane];
            const uint4 v1 = sx1[c][lane];
            const float xsc = sxd[c][lane >> 1];
            const int xsum8 = USE_HFMA2 ? 0 : (8 * sxsum[c][lane]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if constexpr (USE_HFMA2) {
                    acc[r][c] = fmaf(dw[r] * xsc, dot16_q4_hfma2(wh[r], v0, v1), acc[r][c]);
                } else {
                    acc[r][c] = fmaf(dw[r] * xsc, static_cast<float>(dot16_q4_xmad(wu[r], v0, v1) - xsum8), acc[r][c]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row_g + sub * R + r;
        if (row < n_out) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                if constexpr (!FULL8) {
                    if (c >= ncols) break;
                }
                const float s = subwarp_sum<32>(acc[r][c]);
                if (lane == 0) out[static_cast<std::size_t>(c) * static_cast<std::size_t>(n_out) + row] = s;
            }
        }
    }
}

}  // namespace df2
}  // namespace p100

#endif  // __CUDACC__
