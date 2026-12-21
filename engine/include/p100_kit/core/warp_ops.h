// p100_kit/core/warp_ops.h - Warp32 / sub-warp shuffle reductions and bank-conflict-free SMEM swizzles.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_runtime.h>

namespace p100 {

// Sub-warp sum over W lanes (W in {2, 4, 8, 16, 32}).
template <int W>
static __device__ __forceinline__ float subwarp_sum(float v) {
#pragma unroll
    for (int o = W / 2; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o, W);
    }
    return v;
}

// Sub-warp int32 sum over W lanes (W in {2, 4, 8, 16, 32}).
template <int W>
static __device__ __forceinline__ int subwarp_sum_i32(int v) {
#pragma unroll
    for (int o = W / 2; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o, W);
    }
    return v;
}

// Full warp32 max reduction.
static __device__ __forceinline__ float warp32_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

// 8-head reduce-scatter across 16 lanes (half-warp, 7 shuffles).
// Output: lanes (2*h, 2*h+1) hold the full 16-lane sum for head h = lane16 >> 1.
static __device__ __forceinline__ float reduce8_16(float p0, float p1, float p2, float p3,
                                                   float p4, float p5, float p6, float p7, int lane16) {
    const bool b8 = (lane16 & 8) != 0;
    const float r0 = (b8 ? p4 : p0) + __shfl_xor_sync(0xffffffffu, b8 ? p0 : p4, 8);
    const float r1 = (b8 ? p5 : p1) + __shfl_xor_sync(0xffffffffu, b8 ? p1 : p5, 8);
    const float r2 = (b8 ? p6 : p2) + __shfl_xor_sync(0xffffffffu, b8 ? p2 : p6, 8);
    const float r3 = (b8 ? p7 : p3) + __shfl_xor_sync(0xffffffffu, b8 ? p3 : p7, 8);
    const bool b4 = (lane16 & 4) != 0;
    const float q0 = (b4 ? r2 : r0) + __shfl_xor_sync(0xffffffffu, b4 ? r0 : r2, 4);
    const float q1 = (b4 ? r3 : r1) + __shfl_xor_sync(0xffffffffu, b4 ? r1 : r3, 4);
    const bool b2 = (lane16 & 2) != 0;
    float s = (b2 ? q1 : q0) + __shfl_xor_sync(0xffffffffu, b2 ? q0 : q1, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    return s;
}

// 12-head reduce-scatter across 16 lanes (half-warp, 15 shuffles).
// Output: lane16 in [0..11] holds the full 16-lane sum for head h = lane16.
static __device__ __forceinline__ float reduce12_16(const float (&p)[12], int lane16) {
    const bool b8 = (lane16 & 8) != 0;
    const float r0 = (b8 ? p[8]  : p[0]) + __shfl_xor_sync(0xffffffffu, b8 ? p[0] : p[8],  8);
    const float r1 = (b8 ? p[9]  : p[1]) + __shfl_xor_sync(0xffffffffu, b8 ? p[1] : p[9],  8);
    const float r2 = (b8 ? p[10] : p[2]) + __shfl_xor_sync(0xffffffffu, b8 ? p[2] : p[10], 8);
    const float r3 = (b8 ? p[11] : p[3]) + __shfl_xor_sync(0xffffffffu, b8 ? p[3] : p[11], 8);
    const float r4 = p[4] + __shfl_xor_sync(0xffffffffu, p[4], 8);
    const float r5 = p[5] + __shfl_xor_sync(0xffffffffu, p[5], 8);
    const float r6 = p[6] + __shfl_xor_sync(0xffffffffu, p[6], 8);
    const float r7 = p[7] + __shfl_xor_sync(0xffffffffu, p[7], 8);
    const bool b4 = (lane16 & 4) != 0;
    const float q0 = (b4 ? r4 : r0) + __shfl_xor_sync(0xffffffffu, b4 ? r0 : r4, 4);
    const float q1 = (b4 ? r5 : r1) + __shfl_xor_sync(0xffffffffu, b4 ? r1 : r5, 4);
    const float q2 = (b4 ? r6 : r2) + __shfl_xor_sync(0xffffffffu, b4 ? r2 : r6, 4);
    const float q3 = (b4 ? r7 : r3) + __shfl_xor_sync(0xffffffffu, b4 ? r3 : r7, 4);
    const bool b2 = (lane16 & 2) != 0;
    const float t0 = (b2 ? q2 : q0) + __shfl_xor_sync(0xffffffffu, b2 ? q0 : q2, 2);
    const float t1 = (b2 ? q3 : q1) + __shfl_xor_sync(0xffffffffu, b2 ? q1 : q3, 2);
    const bool b1 = (lane16 & 1) != 0;
    return (b1 ? t1 : t0) + __shfl_xor_sync(0xffffffffu, b1 ? t0 : t1, 1);
}

// XOR-swizzled uint4 index inside a 32-element (64-byte) s16x2 SMEM staging tile:
// 4 uint4s per block (64 B = 16 banks), XORing sub-index `i` with `(lb >> 1) & 3` avoids
// 2-way bank conflicts when adjacent lanes read consecutive blocks with uint4 LDS.128.
static __device__ __forceinline__ int swz_b32_u4(int lb, int i) {
    return (lb << 2) | (i ^ ((lb >> 1) & 3));
}

}  // namespace p100

#endif  // __CUDACC__
