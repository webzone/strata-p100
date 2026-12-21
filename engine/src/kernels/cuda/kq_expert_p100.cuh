// src/kernels/cuda/kq_expert_p100.cuh - Layer-2 Strata grouped MoE expert kernels on Tesla P100 (sm_60).
//
// Opt-in via STRATA_KQ_EXPERT_P100=1 or STRATA_KQ_EXPERT_SM60=1 (default OFF).
// Included by iq_kernels.cu under STRATA_EXPERIMENTAL_SM60 (inside namespace strata::kernels, never anonymous).
//
// Layer-1 GGUF XOR-swizzled s16x2 SMEM staging, zero-spill quarter-block XMAD row dots, and I-quant
// (IQ2_XXS/IQ2_XS/IQ3_XXS/IQ3_S/IQ2_S) XMAD subblock decoders come from include/p100_kit/p100_gguf_dot.cuh;
// this file owns only Strata's grouped expert schedule (NativeExpertLayout, grp_ptr/grp_start/ent_tok/ent_dst)
// and fused SwiGLU + q8_1 epilogue.
#pragma once

#if defined(STRATA_EXPERIMENTAL_SM60) && !defined(__HIPCC__)

// Requires "p100_kit/p100_gguf_dot.cuh" included at file scope by iq_kernels.cu.
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace kq_p100_exp {

constexpr int THREADS = 256;
constexpr int GU_TPR = 8;                    // 256 / 8 = 32 (gate, up) pairs per CTA (= 1 q8_1 block of n_ff)
constexpr int GU_RPB = THREADS / GU_TPR;     // 32
constexpr int DN_TPR = 4;                    // 256 / 4 = 64 output rows per CTA
constexpr int DN_RPB = THREADS / DN_TPR;     // 64
constexpr int NT = 4;                        // entries staged per tile for K-quants / Q8_0 / Q4_0 / IQ4_NL

static_assert(sizeof(block_q8_1) == sizeof(p100::gguf::Q81Block), "Q8_1 binary layout match");

template <int T>
__device__ __forceinline__ const uint32_t* iq_grid_ptr() {
    if constexpr (T == p100::gguf::kTypeIQ2_XXS)      return reinterpret_cast<const uint32_t*>(iq2xxs_grid);
    else if constexpr (T == p100::gguf::kTypeIQ2_XS)  return reinterpret_cast<const uint32_t*>(iq2xs_grid);
    else if constexpr (T == p100::gguf::kTypeIQ3_XXS) return iq3xxs_grid;
    else if constexpr (T == p100::gguf::kTypeIQ3_S)   return iq3s_grid;
    else                                              return reinterpret_cast<const uint32_t*>(iq2s_grid);
}

template <int TG, int NTC>
__device__ __forceinline__ void gu_step(const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
                                        const uint4* __restrict__ sx_u4, const float* __restrict__ sd,
                                        const int16_t* __restrict__ ss16, int dim, int sub, int rloc,
                                        float (&s_gate)[NT][GU_RPB], float (&s_up)[NT][GU_RPB]) {
    float sg[NTC], su[NTC];
    p100::gguf::row_dot<TG, NTC, GU_TPR>(w_gate, sx_u4, sd, ss16, dim, sub, sg);
    p100::gguf::row_dot<TG, NTC, GU_TPR>(w_up,   sx_u4, sd, ss16, dim, sub, su);
#pragma unroll
    for (int j = 0; j < NTC; ++j) {
        const float vg = p100::subwarp_sum<GU_TPR>(sg[j]);
        const float vu = p100::subwarp_sum<GU_TPR>(su[j]);
        if (sub == 0) { s_gate[j][rloc] = vg; s_up[j][rloc] = vu; }
    }
}

template <int TD, int NTC>
__device__ __forceinline__ void dn_step(const uint8_t* __restrict__ w_dn, const uint4* __restrict__ sx_u4,
                                        const float* __restrict__ sd, const int16_t* __restrict__ ss16,
                                        int dim, int sub, bool valid, int row, int c0, int64_t n_embd,
                                        const int32_t* __restrict__ ent_dst, float* __restrict__ out) {
    float acc[NTC];
    if (valid) {
        p100::gguf::row_dot<TD, NTC, DN_TPR>(w_dn, sx_u4, sd, ss16, dim, sub, acc);
    } else {
#pragma unroll
        for (int j = 0; j < NTC; ++j) acc[j] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < NTC; ++j) {
        const float v = p100::subwarp_sum<DN_TPR>(acc[j]);
        if (sub == 0 && valid) out[std::size_t(ent_dst[c0 + j]) * n_embd + row] = v;
    }
}

template <int TG>
__global__ void __launch_bounds__(THREADS, 2)
gu_fused_kernel(const unsigned long long* __restrict__ grp_ptr,
                const int32_t* __restrict__ grp_start,
                const int32_t* __restrict__ n_groups,
                const int32_t* __restrict__ ent_tok,
                const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                block_q8_1* __restrict__ hq) {
    extern __shared__ int4 kq_p100_exp_smem[];
    __shared__ float s_gate[NT][GU_RPB];
    __shared__ float s_up[NT][GU_RPB];

    const int ng = *n_groups;
    const int tid = int(threadIdx.x);
    const int rloc = tid / GU_TPR, sub = tid & (GU_TPR - 1);
    const int warp = tid >> 5, lane = tid & 31;
    const int dim = int(L.n_embd), nb = dim >> 5, hb = int(L.n_ff >> 5);
    const int r0 = int(blockIdx.x) * GU_RPB;

    uint4* sx_u4; float* sd; int16_t* ss16;
    p100::gguf::partition_stage_smem(kq_p100_exp_smem, NT, dim, sx_u4, sd, ss16);

    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* w_gate = blob + std::size_t(r0 + rloc) * L.gu_row;
        const uint8_t* w_up   = blob + L.up_off + std::size_t(r0 + rloc) * L.gu_row;

        for (int c0 = e0; c0 < e1; c0 += NT) {
            const int cn = (e1 - c0 < NT) ? (e1 - c0) : NT;
            __syncthreads();
            const int tot = cn * nb;
            for (int idx = tid; idx < tot; idx += THREADS) {
                const int j = idx / nb, b = idx - j * nb;
                const auto* xb = reinterpret_cast<const p100::gguf::Q81Block*>(
                    xq + std::size_t(ent_tok[c0 + j]) * nb + b);
                p100::gguf::stage_q8_1_block(xb, j, b, nb, sx_u4, sd, ss16);
            }
            __syncthreads();

            switch (cn) {
                case 1: gu_step<TG, 1>(w_gate, w_up, sx_u4, sd, ss16, dim, sub, rloc, s_gate, s_up); break;
                case 2: gu_step<TG, 2>(w_gate, w_up, sx_u4, sd, ss16, dim, sub, rloc, s_gate, s_up); break;
                case 3: gu_step<TG, 3>(w_gate, w_up, sx_u4, sd, ss16, dim, sub, rloc, s_gate, s_up); break;
                default: gu_step<TG, 4>(w_gate, w_up, sx_u4, sd, ss16, dim, sub, rloc, s_gate, s_up); break;
            }
            __syncthreads();

            if (warp < cn) {
                const float gg = s_gate[warp][lane];
                const float uu = s_up[warp][lane];
                const float xi = (gg / (1.0f + __expf(-gg))) * uu;
                const float amax = p100::warp32_max(fabsf(xi));
                const float sum  = p100::subwarp_sum<32>(xi);
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t q = q8_1_quant(xi, d, amax);
                block_q8_1* y = hq + std::size_t(c0 + warp) * hb + blockIdx.x;
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, sum);
            }
        }
    }
}

template <int TD>
__global__ void __launch_bounds__(THREADS, 2)
down_kernel(const unsigned long long* __restrict__ grp_ptr,
            const int32_t* __restrict__ grp_start,
            const int32_t* __restrict__ n_groups,
            const int32_t* __restrict__ ent_dst,
            const block_q8_1* __restrict__ hq, NativeExpertLayout L,
            float* __restrict__ out) {
    extern __shared__ int4 kq_p100_dn_smem[];

    const int ng = *n_groups;
    const int tid = int(threadIdx.x);
    const int rloc = tid / DN_TPR, sub = tid & (DN_TPR - 1);
    const int dim = int(L.n_ff), nb = dim >> 5;
    const int row = int(blockIdx.x) * DN_RPB + rloc;
    const bool valid = row < int(L.n_embd);

    uint4* sx_u4; float* sd; int16_t* ss16;
    p100::gguf::partition_stage_smem(kq_p100_dn_smem, NT, dim, sx_u4, sd, ss16);

    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off;
        const uint8_t* w_dn = blob + std::size_t(valid ? row : 0) * L.d_row;

        for (int c0 = e0; c0 < e1; c0 += NT) {
            const int cn = (e1 - c0 < NT) ? (e1 - c0) : NT;
            __syncthreads();
            const int tot = cn * nb;
            for (int idx = tid; idx < tot; idx += THREADS) {
                const int j = idx / nb, b = idx - j * nb;
                const auto* xb = reinterpret_cast<const p100::gguf::Q81Block*>(
                    hq + std::size_t(c0 + j) * nb + b);
                p100::gguf::stage_q8_1_block(xb, j, b, nb, sx_u4, sd, ss16);
            }
            __syncthreads();

            switch (cn) {
                case 1: dn_step<TD, 1>(w_dn, sx_u4, sd, ss16, dim, sub, valid, row, c0, L.n_embd, ent_dst, out); break;
                case 2: dn_step<TD, 2>(w_dn, sx_u4, sd, ss16, dim, sub, valid, row, c0, L.n_embd, ent_dst, out); break;
                case 3: dn_step<TD, 3>(w_dn, sx_u4, sd, ss16, dim, sub, valid, row, c0, L.n_embd, ent_dst, out); break;
                default: dn_step<TD, 4>(w_dn, sx_u4, sd, ss16, dim, sub, valid, row, c0, L.n_embd, ent_dst, out); break;
            }
        }
    }
}

// High-occupancy 512-thread (16 lanes/row x 32 rows) fused gate + up + SwiGLU + q8_1 kernel for I-quants on sm_60.
// Delegates subblock decoding and XMAD dots directly to p100-kit (p100::gguf::iq_subblock_dot_*).
template <int TG>
__global__ void __launch_bounds__(512, 2)
gu_iq_fused_kernel(const unsigned long long* __restrict__ grp_ptr,
                   const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups,
                   const int32_t* __restrict__ ent_tok,
                   const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                   block_q8_1* __restrict__ hq) {
    constexpr int NTHR = 512, GTPR = 16, NCM = 2;
    __shared__ float s_gate[NCM][GU_RPB];
    __shared__ float s_up[NCM][GU_RPB];
    extern __shared__ uint32_t kqe_iq_raw[];

    const uint32_t* sgrid = iq_grid_ptr<TG>();
    const int tid = int(threadIdx.x);
    const int ng = *n_groups;
    const int lane = tid & 31, warp = tid >> 5;
    const int li = tid & (GTPR - 1), rl = tid / GTPR;   // 16 lanes/row, 32 rows/CTA
    const int n_embd = int(L.n_embd), nb32 = n_embd / 32, hb = int(L.n_ff / 32);
    const int r0 = int(blockIdx.x) * GU_RPB;
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(kqe_iq_raw);

    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* row_gate = blob + std::size_t(r0 + rl) * L.gu_row;
        const uint8_t* row_up   = blob + L.up_off + std::size_t(r0 + rl) * L.gu_row;

        for (int c0 = e0; c0 < e1; c0 += NCM) {
            const int cn = (e1 - c0 < NCM) ? (e1 - c0) : NCM;
            if (cn == 1) {
                float ag[1] = {0.0f}, au[1] = {0.0f};
                const block_q8_1* xbase = xq + std::size_t(ent_tok[c0]) * nb32;
                for (int lb32 = li; lb32 < nb32; lb32 += GTPR) {
                    const int lb = lb32 >> 3, sub = lb32 & 7;
                    const block_q8_1* xb[1] = { xbase + lb32 };
                    const uint8_t* bg = row_gate + std::size_t(lb) * p100::gguf::IqTraits<TG>::kBlockBytes;
                    const float dg = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(bg))));
                    p100::gguf::iq_subblock_dot_xmad<TG, 1, true>(bg, dg, sgrid, xb, sub, ag);
                    const uint8_t* bu = row_up   + std::size_t(lb) * p100::gguf::IqTraits<TG>::kBlockBytes;
                    const float du = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(bu))));
                    p100::gguf::iq_subblock_dot_xmad<TG, 1, true>(bu, du, sgrid, xb, sub, au);
                }
                const float vg = p100::subwarp_sum<GTPR>(ag[0]);
                const float vu = p100::subwarp_sum<GTPR>(au[0]);
                if (li == 0) { s_gate[0][rl] = vg; s_up[0][rl] = vu; }
            } else {
                __syncthreads();
                for (int j = 0; j < 2; ++j) {
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(xq + std::size_t(ent_tok[c0 + j]) * nb32);
                    for (int i = tid; i < nb32 * 9; i += NTHR) kqe_iq_raw[j * nb32 * 9 + i] = src[i];
                }
                __syncthreads();
                float ag[2] = {0.0f, 0.0f}, au[2] = {0.0f, 0.0f};
                for (int lb32 = li; lb32 < nb32; lb32 += GTPR) {
                    const int lb = lb32 >> 3, sub = lb32 & 7;
                    const uint8_t* bg = row_gate + std::size_t(lb) * p100::gguf::IqTraits<TG>::kBlockBytes;
                    const uint8_t* bu = row_up   + std::size_t(lb) * p100::gguf::IqTraits<TG>::kBlockBytes;
                    const float dg = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(bg))));
                    const float du = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(bu))));
                    const block_q8_1* xb[2] = { sx + lb32, sx + nb32 + lb32 };
                    p100::gguf::iq_subblock_dot_gu_xmad<TG, 2, false>(bg, bu, dg, du, sgrid, xb, sub, ag, au);
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float vg = p100::subwarp_sum<GTPR>(ag[j]);
                    const float vu = p100::subwarp_sum<GTPR>(au[j]);
                    if (li == 0) { s_gate[j][rl] = vg; s_up[j][rl] = vu; }
                }
            }
            __syncthreads();
            if (warp < cn) {
                const float gg = s_gate[warp][lane];
                const float uu = s_up[warp][lane];
                const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
                const float amax = p100::warp32_max(fabsf(xi));
                const float sum  = p100::subwarp_sum<32>(xi);
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t q = q8_1_quant(xi, d, amax);
                block_q8_1* y = hq + std::size_t(c0 + warp) * hb + blockIdx.x;
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, sum);
            }
            __syncthreads();
        }
    }
}

// High-occupancy 256-thread (16 lanes/row x 16 rows/CTA) I-quant down projection on sm_60 (0 loop at n_ff == 512).
template <int TD>
__global__ void __launch_bounds__(256, 6)
down_iq_kernel(const unsigned long long* __restrict__ grp_ptr,
               const int32_t* __restrict__ grp_start,
               const int32_t* __restrict__ n_groups,
               const int32_t* __restrict__ ent_dst,
               const block_q8_1* __restrict__ hq, NativeExpertLayout L,
               float* __restrict__ out) {
    constexpr int NCM = 2, IQ_DTPR = 16, IQ_DRB = 16;
    extern __shared__ uint32_t kqe_diq_raw[];

    const uint32_t* sgrid = iq_grid_ptr<TD>();
    const int tid = int(threadIdx.x);
    const int ng = *n_groups;
    const int li = tid & (IQ_DTPR - 1), rl = tid / IQ_DTPR;
    const int n_ff = int(L.n_ff), nb32 = n_ff / 32, nrow = int(L.n_embd);
    const block_q8_1* sh = reinterpret_cast<const block_q8_1*>(kqe_diq_raw);
    const int r = int(blockIdx.x) * IQ_DRB + rl;
    const bool live = r < nrow;

    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* row = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off + std::size_t(live ? r : 0) * L.d_row;

        for (int c0 = e0; c0 < e1; c0 += NCM) {
            const int cn = (e1 - c0 < NCM) ? (e1 - c0) : NCM;
            if (cn == 1) {
                float acc[1] = {0.0f};
                if (live) {
                    const block_q8_1* hbase = hq + std::size_t(c0) * nb32;
                    if (nb32 == 16) {
                        const int lb = li >> 3, sub = li & 7;
                        const uint8_t* blk = row + std::size_t(lb) * p100::gguf::IqTraits<TD>::kBlockBytes;
                        const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
                        const block_q8_1* xb[1] = { hbase + li };
                        p100::gguf::iq_subblock_dot_xmad<TD, 1, true>(blk, d, sgrid, xb, sub, acc);
                    } else {
                        for (int lb32 = li; lb32 < nb32; lb32 += IQ_DTPR) {
                            const int lb = lb32 >> 3, sub = lb32 & 7;
                            const uint8_t* blk = row + std::size_t(lb) * p100::gguf::IqTraits<TD>::kBlockBytes;
                            const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
                            const block_q8_1* xb[1] = { hbase + lb32 };
                            p100::gguf::iq_subblock_dot_xmad<TD, 1, true>(blk, d, sgrid, xb, sub, acc);
                        }
                    }
                }
                const float v = p100::subwarp_sum<IQ_DTPR>(acc[0]);
                if (li == 0 && live) out[std::size_t(ent_dst[c0]) * L.n_embd + r] = v;
            } else {
                __syncthreads();
                for (int j = 0; j < 2; ++j) {
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + std::size_t(c0 + j) * nb32);
                    for (int i = tid; i < nb32 * 9; i += 256) kqe_diq_raw[j * nb32 * 9 + i] = src[i];
                }
                __syncthreads();
                float acc[2] = {0.0f, 0.0f};
                if (live) {
                    for (int lb32 = li; lb32 < nb32; lb32 += IQ_DTPR) {
                        const int lb = lb32 >> 3, sub = lb32 & 7;
                        const uint8_t* blk = row + std::size_t(lb) * p100::gguf::IqTraits<TD>::kBlockBytes;
                        const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
                        const block_q8_1* xb[2] = { sh + lb32, sh + nb32 + lb32 };
                        p100::gguf::iq_subblock_dot_xmad<TD, 2, false>(blk, d, sgrid, xb, sub, acc);
                    }
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float v = p100::subwarp_sum<IQ_DTPR>(acc[j]);
                    if (li == 0 && live) out[std::size_t(ent_dst[c0 + j]) * L.n_embd + r] = v;
                }
            }
        }
    }
}

inline bool is_current_sm60() {
    static int cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (cache[dev] == 0) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            cache[dev] = p100::is_sm60_arch(maj, mnr) ? 1 : -1;
        } else {
            (void) cudaGetLastError();
            cache[dev] = -1;
        }
    }
    return cache[dev] > 0;
}

inline int mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_KQ_EXPERT_P100");
        if (v == nullptr || v[0] == '\0') v = std::getenv("STRATA_KQ_EXPERT_SM60");
        const int x = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
        if (x == 1)
            std::fprintf(stderr, "strata kq_p100_exp: GP100 sm_60 XMAD MoE expert kernels active "
                                 "(Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/IQ4_NL/IQ4_XS; IQ2/IQ3 on sm_60 Mode-8; "
                                 "STRATA_KQ_EXPERT_P100=1; p100-kit v%s)\n",
                         P100_KIT_VERSION_STRING);
        else if (x >= 2)
            std::fprintf(stderr, "strata kq_p100_exp: GP100 sm_60 XMAD MoE expert kernels active "
                                 "(Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/IQ4_NL/IQ4_XS + IQ3_S/IQ3_XXS/IQ2_S/IQ2_XS/IQ2_XXS; "
                                 "STRATA_KQ_EXPERT_P100=%d; p100-kit v%s)\n",
                         x, P100_KIT_VERSION_STRING);
        return x;
    }();
    return m;
}

inline bool enabled() {
    const int m = mode();
    if (m <= 0) return false;
    return m >= 3 || is_current_sm60();
}

inline bool kq_type_ok(int t, int64_t dim) noexcept {
    if (t == p100::gguf::kTypeQ4_0 || t == p100::gguf::kTypeQ8_0 || t == p100::gguf::kTypeIQ4_NL) {
        return dim >= 32 && (dim % 32) == 0;
    }
    if (t == p100::gguf::kTypeQ4_K || t == p100::gguf::kTypeQ5_K ||
        t == p100::gguf::kTypeQ6_K || t == p100::gguf::kTypeIQ4_XS) {
        return dim >= 256 && (dim % 256) == 0;
    }
    return false;
}

inline bool iq_type_ok(int t, int64_t dim) noexcept {
    return mode() >= 2 && p100::gguf::is_iq_xmad_type(t) && dim >= 256 && (dim % 256) == 0 && dim <= 4096;
}

inline bool can_launch_gu(const NativeExpertLayout& L) noexcept {
    if (L.had_block != 0 || L.tail_off != 0 || (L.n_ff % GU_RPB) != 0) return false;
    if (iq_type_ok(L.gu_type, L.n_embd)) {
        return (L.up_off % 2) == 0 && (L.gu_row % 2) == 0;
    }
    if (!kq_type_ok(L.gu_type, L.n_embd)) return false;
    return p100::gguf::stage_bytes(NT, int(L.n_embd)) + 2u * NT * GU_RPB * sizeof(float) <= p100::gguf::kMaxSmemBytes;
}

inline bool can_launch_down(const NativeExpertLayout& L) noexcept {
    if (L.had_block != 0 || L.tail_off != 0) return false;
    if (iq_type_ok(L.d_type, L.n_ff)) {
        return (L.down_off % 2) == 0 && (L.d_row % 2) == 0 && L.n_ff <= 2048;
    }
    if (!kq_type_ok(L.d_type, L.n_ff)) return false;
    return p100::gguf::stage_bytes(NT, int(L.n_ff)) <= p100::gguf::kMaxSmemBytes;
}

inline bool launch_gu_fused(const NativeExpertLayout& L, int64_t gy, cudaStream_t s,
                            const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                            const int32_t* ent_tok, const block_q8_1* X, block_q8_1* hq) {
    if (!enabled() || !can_launch_gu(L)) return false;
    const dim3 grid_gu(unsigned(L.n_ff / GU_RPB), unsigned(gy));
    if (p100::gguf::is_iq_xmad_type(L.gu_type)) {
        const std::size_t sh = 2u * std::size_t(L.n_embd / 32) * sizeof(block_q8_1);
        switch (L.gu_type) {
            case p100::gguf::kTypeIQ2_XXS: gu_iq_fused_kernel<p100::gguf::kTypeIQ2_XXS><<<grid_gu, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
            case p100::gguf::kTypeIQ2_XS:  gu_iq_fused_kernel<p100::gguf::kTypeIQ2_XS><<<grid_gu, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
            case p100::gguf::kTypeIQ3_XXS: gu_iq_fused_kernel<p100::gguf::kTypeIQ3_XXS><<<grid_gu, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
            case p100::gguf::kTypeIQ3_S:   gu_iq_fused_kernel<p100::gguf::kTypeIQ3_S><<<grid_gu, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
            case p100::gguf::kTypeIQ2_S:   gu_iq_fused_kernel<p100::gguf::kTypeIQ2_S><<<grid_gu, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
            default: return false;
        }
    }
    const std::size_t sh_gu = p100::gguf::stage_bytes(NT, int(L.n_embd));
    switch (L.gu_type) {
        case p100::gguf::kTypeQ4_0:   gu_fused_kernel<p100::gguf::kTypeQ4_0><<<grid_gu, THREADS, sh_gu, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
        case p100::gguf::kTypeQ8_0:   gu_fused_kernel<p100::gguf::kTypeQ8_0><<<grid_gu, THREADS, sh_gu, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
        case p100::gguf::kTypeIQ4_NL: gu_fused_kernel<p100::gguf::kTypeIQ4_NL><<<grid_gu, THREADS, sh_gu, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
        case p100::gguf::kTypeQ4_K:   gu_fused_kernel<p100::gguf::kTypeQ4_K><<<grid_gu, THREADS, sh_gu, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
        case p100::gguf::kTypeQ5_K:   gu_fused_kernel<p100::gguf::kTypeQ5_K><<<grid_gu, THREADS, sh_gu, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
        case p100::gguf::kTypeQ6_K:   gu_fused_kernel<p100::gguf::kTypeQ6_K><<<grid_gu, THREADS, sh_gu, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
        case p100::gguf::kTypeIQ4_XS: gu_fused_kernel<p100::gguf::kTypeIQ4_XS><<<grid_gu, THREADS, sh_gu, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); return true;
        default: return false;
    }
}

inline bool launch_down(const NativeExpertLayout& L, int64_t gy, cudaStream_t s,
                        const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                        const int32_t* ent_dst, const block_q8_1* hq, float* out) {
    if (!enabled() || !can_launch_down(L)) return false;
    if (p100::gguf::is_iq_xmad_type(L.d_type)) {
        const dim3 grid_dn(unsigned((L.n_embd + 15) / 16), unsigned(gy));
        const std::size_t sh = 2u * std::size_t(L.n_ff / 32) * sizeof(block_q8_1);
        switch (L.d_type) {
            case p100::gguf::kTypeIQ2_XXS: down_iq_kernel<p100::gguf::kTypeIQ2_XXS><<<grid_dn, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
            case p100::gguf::kTypeIQ2_XS:  down_iq_kernel<p100::gguf::kTypeIQ2_XS><<<grid_dn, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
            case p100::gguf::kTypeIQ3_XXS: down_iq_kernel<p100::gguf::kTypeIQ3_XXS><<<grid_dn, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
            case p100::gguf::kTypeIQ3_S:   down_iq_kernel<p100::gguf::kTypeIQ3_S><<<grid_dn, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
            case p100::gguf::kTypeIQ2_S:   down_iq_kernel<p100::gguf::kTypeIQ2_S><<<grid_dn, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
            default: return false;
        }
    }
    const std::size_t sh_dn = p100::gguf::stage_bytes(NT, int(L.n_ff));
    const dim3 grid_dn(unsigned((L.n_embd + DN_RPB - 1) / DN_RPB), unsigned(gy));
    switch (L.d_type) {
        case p100::gguf::kTypeQ4_0:   down_kernel<p100::gguf::kTypeQ4_0><<<grid_dn, THREADS, sh_dn, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
        case p100::gguf::kTypeQ8_0:   down_kernel<p100::gguf::kTypeQ8_0><<<grid_dn, THREADS, sh_dn, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
        case p100::gguf::kTypeIQ4_NL: down_kernel<p100::gguf::kTypeIQ4_NL><<<grid_dn, THREADS, sh_dn, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
        case p100::gguf::kTypeQ4_K:   down_kernel<p100::gguf::kTypeQ4_K><<<grid_dn, THREADS, sh_dn, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
        case p100::gguf::kTypeQ5_K:   down_kernel<p100::gguf::kTypeQ5_K><<<grid_dn, THREADS, sh_dn, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
        case p100::gguf::kTypeQ6_K:   down_kernel<p100::gguf::kTypeQ6_K><<<grid_dn, THREADS, sh_dn, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
        case p100::gguf::kTypeIQ4_XS: down_kernel<p100::gguf::kTypeIQ4_XS><<<grid_dn, THREADS, sh_dn, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); return true;
        default: return false;
    }
}

inline bool launch_pair(const NativeExpertLayout& L, int64_t gy, cudaStream_t s,
                        const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                        const int32_t* ent_dst, const int32_t* ent_tok,
                        const block_q8_1* X, block_q8_1* hq, float* out) {
    if (!enabled() || !can_launch_gu(L) || !can_launch_down(L)) return false;
    if (!launch_gu_fused(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, X, hq)) return false;
    return launch_down(L, gy, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
}

}  // namespace kq_p100_exp

#endif  // STRATA_EXPERIMENTAL_SM60 && !__HIPCC__
