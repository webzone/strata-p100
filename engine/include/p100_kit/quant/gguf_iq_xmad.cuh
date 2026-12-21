// p100_kit/quant/gguf_iq_xmad.cuh - Pascal GP100 (sm_60) XMAD sub-block decoders and MMVQ for GGUF I-quants.
//
// Supports IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), and IQ2_S (22) with branchless
// __vcmpne4/__vsub4 sign application, single-PRMT s8->s16x2 sign-extension, and full-rate Pascal XMAD.
// Engine-agnostic: callers pass a pointer to the device-resident GGML grid table for type T.
// Adapted with attribution from MIT-licensed ggml/llama.cpp and P100-Strata-Special-Kernels (<= eb3d2e4).
#pragma once

#include "../core/arch.h"
#include "../core/math_intrinsics.h"
#include "../core/warp_ops.h"
#include "gguf_blocks.h"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace p100 {
namespace gguf {

template <int T>
struct IqTraits;

template <> struct IqTraits<kTypeIQ2_XXS> { static constexpr int kBlockBytes = 66,  kGridU32 = 512;  };
template <> struct IqTraits<kTypeIQ2_XS>  { static constexpr int kBlockBytes = 74,  kGridU32 = 1024; };
template <> struct IqTraits<kTypeIQ3_XXS> { static constexpr int kBlockBytes = 98,  kGridU32 = 256;  };
template <> struct IqTraits<kTypeIQ3_S>   { static constexpr int kBlockBytes = 110, kGridU32 = 512;  };
template <> struct IqTraits<kTypeIQ2_S>   { static constexpr int kBlockBytes = 82,  kGridU32 = 2048; };

static P100_HD constexpr bool is_iq_xmad_type(int t) noexcept {
    return t == kTypeIQ2_XXS || t == kTypeIQ2_XS || t == kTypeIQ3_XXS || t == kTypeIQ3_S || t == kTypeIQ2_S;
}

// Per-subblock (32-element slice, sub in 0..7 of a 256-element superblock) header loader, quad decoder, and scale finalizer.
template <int T>
struct IqSubblockHeader {
    uint32_t qs0 = 0, qs1 = 0, aux32 = 0, signs32 = 0, qh_b = 0;
    int ls = 0, ls0 = 0, ls1 = 0;

    __device__ __forceinline__ void load(const uint8_t* blk, int sub) {
        if constexpr (T == kTypeIQ3_S) {
            qs0     = ld32_a2(blk + 2 + 8 * sub);
            qs1     = ld32_a2(blk + 6 + 8 * sub);
            qh_b    = static_cast<uint32_t>(__ldg(blk + 66 + sub));
            signs32 = ld32_a2(blk + 74 + 4 * sub);
            const uint8_t scb = __ldg(blk + 106 + (sub >> 1));
            ls = 1 + 2 * static_cast<int>((sub & 1) ? (scb >> 4) : (scb & 0x0Fu));
        } else if constexpr (T == kTypeIQ3_XXS) {
            qs0   = ld32_a2(blk + 2 + 8 * sub);
            qs1   = ld32_a2(blk + 6 + 8 * sub);
            aux32 = ld32_a2(blk + 66 + 4 * sub);
            ls    = static_cast<int>(aux32 >> 28);
        } else if constexpr (T == kTypeIQ2_XXS) {
            qs0   = ld32_a2(blk + 2 + 8 * sub);
            aux32 = ld32_a2(blk + 6 + 8 * sub);
            ls    = static_cast<int>(aux32 >> 27) | 1;
        } else if constexpr (T == kTypeIQ2_XS) {
            qs0 = ld32_a2(blk + 2 + 8 * sub);
            qs1 = ld32_a2(blk + 6 + 8 * sub);
            const uint8_t scb = __ldg(blk + 66 + sub);
            ls0 = static_cast<int>(scb & 0x0Fu);
            ls1 = static_cast<int>(scb >> 4);
        } else if constexpr (T == kTypeIQ2_S) {
            qs0     = ld32_a2(blk + 2 + 4 * sub);
            signs32 = ld32_a2(blk + 34 + 4 * sub);
            qh_b    = static_cast<uint32_t>(__ldg(blk + 66 + sub));
            const uint8_t scb = __ldg(blk + 74 + sub);
            ls0 = static_cast<int>(scb & 0x0Fu);
            ls1 = static_cast<int>(scb >> 4);
        }
    }

    // Decodes 8 signed weights (quad i in 0..3 -> elems 8*i .. 8*i+7) into 4 packed s16x2 words for xmad4.
    __device__ __forceinline__ void decode_quad(int i, const uint32_t* grid,
                                                uint32_t& w0, uint32_t& w1,
                                                uint32_t& w2, uint32_t& w3) const {
        uint32_t g_even = 0, g_odd = 0;
        if constexpr (T == kTypeIQ3_S) {
            const uint32_t qw = (i < 2) ? (qs0 >> (16 * i)) : (qs1 >> (16 * (i - 2)));
            const uint32_t qe = (qw & 0xFFu)        | ((qh_b << (8 - 2 * i)) & 0x100u);
            const uint32_t qo = ((qw >> 8) & 0xFFu) | ((qh_b << (7 - 2 * i)) & 0x100u);
            const uint32_t sb = (signs32 >> (8 * i)) & 0xFFu;
            g_even = apply_iq_signs4(__ldg(grid + qe), ((sb & 0x03u) << 7) | ((sb & 0x0Cu) << 21));
            g_odd  = apply_iq_signs4(__ldg(grid + qo), ((sb & 0x30u) << 3) | ((sb & 0xC0u) << 17));
        } else if constexpr (T == kTypeIQ3_XXS) {
            const uint32_t qw = (i < 2) ? (qs0 >> (16 * i)) : (qs1 >> (16 * (i - 2)));
            const uint32_t sg = unpack_ksigns_u8(static_cast<uint8_t>(aux32 >> (7 * i)));
            g_even = apply_iq_signs4(__ldg(grid + (qw & 0xFFu)), sg & 0x08040201u);
            g_odd  = apply_iq_signs4(__ldg(grid + ((qw >> 8) & 0xFFu)), sg & 0x80402010u);
        } else if constexpr (T == kTypeIQ2_XXS) {
            const uint2 gp = __ldg(reinterpret_cast<const uint2*>(grid) + ((qs0 >> (8 * i)) & 0xFFu));
            const uint32_t sg = unpack_ksigns_u8(static_cast<uint8_t>(aux32 >> (7 * i)));
            g_even = apply_iq_signs4(gp.x, sg & 0x08040201u);
            g_odd  = apply_iq_signs4(gp.y, sg & 0x80402010u);
        } else if constexpr (T == kTypeIQ2_XS) {
            const uint32_t q16 = ((i < 2) ? (qs0 >> (16 * i)) : (qs1 >> (16 * (i - 2)))) & 0xFFFFu;
            const uint2 gp = __ldg(reinterpret_cast<const uint2*>(grid) + (q16 & 0x1FFu));
            const uint32_t sg = unpack_ksigns_u8(static_cast<uint8_t>(q16 >> 9));
            g_even = apply_iq_signs4(gp.x, sg & 0x08040201u);
            g_odd  = apply_iq_signs4(gp.y, sg & 0x80402010u);
        } else if constexpr (T == kTypeIQ2_S) {
            const uint32_t qb = (qs0 >> (8 * i)) & 0xFFu;
            const uint32_t sb = (signs32 >> (8 * i)) & 0xFFu;
            const uint2 gp = __ldg(reinterpret_cast<const uint2*>(grid) + (qb | ((qh_b << (8 - 2 * i)) & 0x300u)));
            g_even = apply_iq_signs4(gp.x, ((sb & 0x03u) << 7) | ((sb & 0x0Cu) << 21));
            g_odd  = apply_iq_signs4(gp.y, ((sb & 0x30u) << 3) | ((sb & 0xC0u) << 17));
        }
        w0 = s8_even_to_s16x2(g_even);
        w1 = s8_odd_to_s16x2(g_even);
        w2 = s8_even_to_s16x2(g_odd);
        w3 = s8_odd_to_s16x2(g_odd);
    }

    // Integer scale finalizer matching GGML / Strata bit-exact I-quant subblock integer scaling.
    __device__ __forceinline__ int finalize(int s0, int s1) const {
        if constexpr (T == kTypeIQ3_S)        return s0 * ls;
        else if constexpr (T == kTypeIQ3_XXS) return (ls * s0 + s0 / 2) / 2;
        else if constexpr (T == kTypeIQ2_XXS) return s0 * ls / 8;
        else                                  return (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
    }
};

template <bool USE_LDG>
static __device__ __forceinline__ uint32_t iq_ld_act_u32(const uint32_t* p) {
    if constexpr (USE_LDG) return __ldg(p);
    else                   return *p;
}

template <bool USE_LDG, typename Q81T>
static __device__ __forceinline__ float iq_ld_act_d(const Q81T* xb) {
    if constexpr (USE_LDG) {
        return __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(&xb->ds))));
    } else {
        return __low2float(xb->ds);
    }
}

// Single-row 32-element I-quant subblock XMAD dot across NC activation columns (Q81Block-compatible struct).
template <int T, int NC, bool USE_LDG, typename Q81T>
static __device__ __forceinline__ void iq_subblock_dot_xmad(const uint8_t* blk, float d, const uint32_t* grid,
                                                            const Q81T* (&xb)[NC], int sub, float (&acc)[NC]) {
    IqSubblockHeader<T> h;
    h.load(blk, sub);
    int s0[NC], s1[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) { s0[j] = 0; s1[j] = 0; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t w0, w1, w2, w3;
        h.decode_quad(i, grid, w0, w1, w2, w3);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(xb[j]->qs);
            const uint32_t u0 = iq_ld_act_u32<USE_LDG>(qp + 2 * i);
            const uint32_t u1 = iq_ld_act_u32<USE_LDG>(qp + 2 * i + 1);
            const uint4 xv = make_uint4(s8_even_to_s16x2(u0), s8_odd_to_s16x2(u0),
                                        s8_even_to_s16x2(u1), s8_odd_to_s16x2(u1));
            if constexpr (T == kTypeIQ2_XS || T == kTypeIQ2_S) {
                if (i >= 2) s1[j] = xmad4(w0, w1, w2, w3, xv, s1[j]);
                else        s0[j] = xmad4(w0, w1, w2, w3, xv, s0[j]);
            } else {
                s0[j] = xmad4(w0, w1, w2, w3, xv, s0[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        acc[j] = fmaf(d * iq_ld_act_d<USE_LDG>(xb[j]), static_cast<float>(h.finalize(s0[j], s1[j])), acc[j]);
    }
}

// Paired gate+up 32-element I-quant subblock XMAD dot sharing unpacked activations across both matrices.
template <int T, int NC, bool USE_LDG, typename Q81T>
static __device__ __forceinline__ void iq_subblock_dot_gu_xmad(const uint8_t* blk_g, const uint8_t* blk_u,
                                                               float dg, float du, const uint32_t* grid,
                                                               const Q81T* (&xb)[NC], int sub,
                                                               float (&acc_g)[NC], float (&acc_u)[NC]) {
    IqSubblockHeader<T> hg, hu;
    hg.load(blk_g, sub);
    hu.load(blk_u, sub);
    int sg0[NC], sg1[NC], su0[NC], su1[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) { sg0[j] = 0; sg1[j] = 0; su0[j] = 0; su1[j] = 0; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
        hg.decode_quad(i, grid, wg0, wg1, wg2, wg3);
        hu.decode_quad(i, grid, wu0, wu1, wu2, wu3);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(xb[j]->qs);
            const uint32_t u0 = iq_ld_act_u32<USE_LDG>(qp + 2 * i);
            const uint32_t u1 = iq_ld_act_u32<USE_LDG>(qp + 2 * i + 1);
            const uint4 xv = make_uint4(s8_even_to_s16x2(u0), s8_odd_to_s16x2(u0),
                                        s8_even_to_s16x2(u1), s8_odd_to_s16x2(u1));
            if constexpr (T == kTypeIQ2_XS || T == kTypeIQ2_S) {
                if (i >= 2) {
                    sg1[j] = xmad4(wg0, wg1, wg2, wg3, xv, sg1[j]);
                    su1[j] = xmad4(wu0, wu1, wu2, wu3, xv, su1[j]);
                } else {
                    sg0[j] = xmad4(wg0, wg1, wg2, wg3, xv, sg0[j]);
                    su0[j] = xmad4(wu0, wu1, wu2, wu3, xv, su0[j]);
                }
            } else {
                sg0[j] = xmad4(wg0, wg1, wg2, wg3, xv, sg0[j]);
                su0[j] = xmad4(wu0, wu1, wu2, wu3, xv, su0[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const float dx = iq_ld_act_d<USE_LDG>(xb[j]);
        acc_g[j] = fmaf(dg * dx, static_cast<float>(hg.finalize(sg0[j], sg1[j])), acc_g[j]);
        acc_u[j] = fmaf(du * dx, static_cast<float>(hu.finalize(su0[j], su1[j])), acc_u[j]);
    }
}

// Standalone dense/row-major I-quant MMVQ kernel (16 lanes/row x 16 rows/CTA = 256 threads, NC <= 2 per pass).
template <int T, int NCOLS>
__global__ void __launch_bounds__(256, 4)
mmvq_iq_xmad_kernel(const uint8_t* __restrict__ W,
                    const Q81Block* __restrict__ X,
                    const uint32_t* __restrict__ grid,
                    float* __restrict__ Y,
                    int K, int N) {
    constexpr int TPR = 16;
    constexpr int RPB = 256 / TPR;
    extern __shared__ uint32_t iq_smem_raw[];

    const int tid = static_cast<int>(threadIdx.x);
    const int li = tid & (TPR - 1);
    const int rl = tid / TPR;
    const int nb32 = K >> 5;
    const std::size_t row_b = static_cast<std::size_t>(K >> 8) * IqTraits<T>::kBlockBytes;
    const Q81Block* sx = reinterpret_cast<const Q81Block*>(iq_smem_raw);

    if constexpr (NCOLS > 1) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(X);
        const int total_u32 = NCOLS * nb32 * 9;
        for (int i = tid; i < total_u32; i += 256) iq_smem_raw[i] = src[i];
        __syncthreads();
    }

    const int row = static_cast<int>(blockIdx.x) * RPB + rl;
    if (row >= N) return;

    const uint8_t* wrow = W + static_cast<std::size_t>(row) * row_b;
    float acc[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

    for (int lb32 = li; lb32 < nb32; lb32 += TPR) {
        const int lb = lb32 >> 3;
        const int sub = lb32 & 7;
        const uint8_t* blk = wrow + static_cast<std::size_t>(lb) * IqTraits<T>::kBlockBytes;
        const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const Q81Block* xb[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            xb[j] = (NCOLS == 1) ? (X + lb32) : (sx + static_cast<std::size_t>(j) * nb32 + lb32);
        }
        iq_subblock_dot_xmad<T, NCOLS, (NCOLS == 1)>(blk, d, grid, xb, sub, acc);
    }

#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        const float v = subwarp_sum<TPR>(acc[j]);
        if (li == 0) Y[static_cast<std::size_t>(j) * static_cast<std::size_t>(N) + row] = v;
    }
}

template <int T>
inline bool launch_mmvq_iq_xmad(const void* W, const Q81Block* X, const uint32_t* grid,
                                float* Y, int K, int N, int M, cudaStream_t stream) {
    if (!is_iq_xmad_type(T) || (K % 256) != 0 || K <= 0 || N <= 0 || M < 1) return false;
    const int nb32 = K >> 5;
    const unsigned blocks = static_cast<unsigned>((N + 15) / 16);
    for (int m = 0; m < M; ) {
        const int rem = M - m;
        const int take = (rem >= 2 && (static_cast<std::size_t>(2) * nb32 * sizeof(Q81Block) <= 32768u)) ? 2 : 1;
        const std::size_t sh = (take > 1) ? (static_cast<std::size_t>(take) * nb32 * sizeof(Q81Block)) : 0u;
        const Q81Block* xm = X + static_cast<std::size_t>(m) * nb32;
        float* ym = Y + static_cast<std::size_t>(m) * N;
        if (take == 2) mmvq_iq_xmad_kernel<T, 2><<<blocks, 256u, sh, stream>>>(static_cast<const uint8_t*>(W), xm, grid, ym, K, N);
        else           mmvq_iq_xmad_kernel<T, 1><<<blocks, 256u, 0u, stream>>>(static_cast<const uint8_t*>(W), xm, grid, ym, K, N);
        m += take;
    }
    return true;
}

}  // namespace gguf
}  // namespace p100

#endif  // __CUDACC__
