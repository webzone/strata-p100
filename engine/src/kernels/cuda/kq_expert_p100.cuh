// src/kernels/cuda/kq_expert_p100.cuh - Layer-2 Strata grouped MoE expert kernels on Tesla P100 (sm_60).
//
// Opt-in via STRATA_KQ_EXPERT_P100=1 (default OFF; upstream expert layouts stay byte-identical when unset).
// Included by iq_kernels.cu under STRATA_EXPERIMENTAL_SM60 (inside namespace strata::kernels, never anonymous).
//
// Layer-1 GGUF XOR-swizzled s16x2 SMEM staging, zero-spill quarter-block XMAD row dots, and warp32 reductions
// come from include/p100_kit/p100_gguf_dot.cuh; this file owns only Strata's grouped expert schedule
// (NativeExpertLayout, grp_ptr/grp_start/ent_tok/ent_dst) and fused SwiGLU + q8_1 epilogue.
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
constexpr int NT = 4;                        // entries staged per tile

static_assert(sizeof(block_q8_1) == sizeof(p100::gguf::Q81Block), "Q8_1 binary layout match");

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
                block_q8_1* y = hq + std::size_t(c0 + warp) * hb + int(blockIdx.x);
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
    extern __shared__ int4 kq_p100_exp_smem[];
    const int ng = *n_groups;
    const int tid = int(threadIdx.x);
    const int rloc = tid / DN_TPR, sub = tid & (DN_TPR - 1);
    const int dim = int(L.n_ff), hb = dim >> 5;
    const int row = int(blockIdx.x) * DN_RPB + rloc;
    const bool valid = row < int(L.n_embd);

    uint4* sx_u4; float* sd; int16_t* ss16;
    p100::gguf::partition_stage_smem(kq_p100_exp_smem, NT, dim, sx_u4, sd, ss16);

    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* w_dn = blob + L.down_off + std::size_t(valid ? row : 0) * L.d_row;

        for (int c0 = e0; c0 < e1; c0 += NT) {
            const int cn = (e1 - c0 < NT) ? (e1 - c0) : NT;
            __syncthreads();
            const int tot = cn * hb;
            for (int idx = tid; idx < tot; idx += THREADS) {
                const int j = idx / hb, b = idx - j * hb;
                const auto* xb = reinterpret_cast<const p100::gguf::Q81Block*>(
                    hq + std::size_t(c0 + j) * hb + b);
                p100::gguf::stage_q8_1_block(xb, j, b, hb, sx_u4, sd, ss16);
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
        const int x = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
        if (x > 0)
            std::fprintf(stderr, "strata kq_p100_exp: GP100 sm_60 XMAD MoE expert kernels active "
                                 "(STRATA_KQ_EXPERT_P100=%d; p100-kit v%s)\n",
                         x, P100_KIT_VERSION_STRING);
        return x;
    }();
    return m;
}

inline bool enabled() {
    const int m = mode();
    if (m <= 0) return false;
    return m >= 2 || is_current_sm60();
}

inline bool type_ok(int t, int64_t dim) noexcept {
    if (t == p100::gguf::kTypeQ4_0 || t == p100::gguf::kTypeQ8_0 || t == p100::gguf::kTypeIQ4_NL) {
        return dim >= 32 && (dim % 32) == 0;
    }
    if (t == p100::gguf::kTypeQ4_K || t == p100::gguf::kTypeQ5_K ||
        t == p100::gguf::kTypeQ6_K || t == p100::gguf::kTypeIQ4_XS) {
        return dim >= 256 && (dim % 256) == 0;
    }
    return false;
}

inline bool can_launch(const NativeExpertLayout& L) noexcept {
    if (L.had_block != 0 || L.tail_off != 0 || (L.n_ff % GU_RPB) != 0) return false;
    if (!type_ok(L.gu_type, L.n_embd) || !type_ok(L.d_type, L.n_ff)) return false;
    if (p100::gguf::stage_bytes(NT, int(L.n_embd)) + 2u * NT * GU_RPB * sizeof(float) > p100::gguf::kMaxSmemBytes) {
        return false;
    }
    if (p100::gguf::stage_bytes(NT, int(L.n_ff)) > p100::gguf::kMaxSmemBytes) return false;
    return true;
}

inline bool launch_pair(const NativeExpertLayout& L, int64_t gy, cudaStream_t s,
                        const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                        const int32_t* ent_dst, const int32_t* ent_tok,
                        const block_q8_1* X, block_q8_1* hq, float* out) {
    if (!enabled() || !can_launch(L)) return false;
    const std::size_t sh_gu = p100::gguf::stage_bytes(NT, int(L.n_embd));
    const dim3 grid_gu(unsigned(L.n_ff / GU_RPB), unsigned(gy));
    switch (L.gu_type) {
        case p100::gguf::kTypeQ4_0:   gu_fused_kernel<p100::gguf::kTypeQ4_0><<<grid_gu, THREADS, sh_gu, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case p100::gguf::kTypeQ8_0:   gu_fused_kernel<p100::gguf::kTypeQ8_0><<<grid_gu, THREADS, sh_gu, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case p100::gguf::kTypeIQ4_NL: gu_fused_kernel<p100::gguf::kTypeIQ4_NL><<<grid_gu, THREADS, sh_gu, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case p100::gguf::kTypeQ4_K:   gu_fused_kernel<p100::gguf::kTypeQ4_K><<<grid_gu, THREADS, sh_gu, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case p100::gguf::kTypeQ5_K:   gu_fused_kernel<p100::gguf::kTypeQ5_K><<<grid_gu, THREADS, sh_gu, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case p100::gguf::kTypeQ6_K:   gu_fused_kernel<p100::gguf::kTypeQ6_K><<<grid_gu, THREADS, sh_gu, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case p100::gguf::kTypeIQ4_XS: gu_fused_kernel<p100::gguf::kTypeIQ4_XS><<<grid_gu, THREADS, sh_gu, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        default: return false;
    }

    const std::size_t sh_dn = p100::gguf::stage_bytes(NT, int(L.n_ff));
    const dim3 grid_dn(unsigned((L.n_embd + DN_RPB - 1) / DN_RPB), unsigned(gy));
    switch (L.d_type) {
        case p100::gguf::kTypeQ4_0:   down_kernel<p100::gguf::kTypeQ4_0><<<grid_dn, THREADS, sh_dn, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case p100::gguf::kTypeQ8_0:   down_kernel<p100::gguf::kTypeQ8_0><<<grid_dn, THREADS, sh_dn, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case p100::gguf::kTypeIQ4_NL: down_kernel<p100::gguf::kTypeIQ4_NL><<<grid_dn, THREADS, sh_dn, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case p100::gguf::kTypeQ4_K:   down_kernel<p100::gguf::kTypeQ4_K><<<grid_dn, THREADS, sh_dn, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case p100::gguf::kTypeQ5_K:   down_kernel<p100::gguf::kTypeQ5_K><<<grid_dn, THREADS, sh_dn, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case p100::gguf::kTypeQ6_K:   down_kernel<p100::gguf::kTypeQ6_K><<<grid_dn, THREADS, sh_dn, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case p100::gguf::kTypeIQ4_XS: down_kernel<p100::gguf::kTypeIQ4_XS><<<grid_dn, THREADS, sh_dn, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        default: return false;
    }
    return true;
}

}  // namespace kq_p100_exp

#endif  // STRATA_EXPERIMENTAL_SM60 && !__HIPCC__
