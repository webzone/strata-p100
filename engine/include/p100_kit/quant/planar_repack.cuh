// p100_kit/quant/planar_repack.cuh - Host and GPU lossless Q8_0 <-> Q8_P and Q4_0 <-> Q4_P converters.
#pragma once

#include "gguf_blocks.h"
#include "planar_layout.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace p100 {
namespace planar {

// ---- Host lossless pack / unpack -----------------------------------------------------------------------
inline void pack_q8_host(const PlanarLayout& L, const uint8_t* src_q8_0, uint8_t* dst_q8p) {
    const int nb = L.nblocks_per_row();
    uint8_t* qs_dst = dst_q8p;
    uint16_t* d_dst = reinterpret_cast<uint16_t*>(dst_q8p + L.qs_bytes);
    for (int r = 0; r < L.N; ++r) {
        const uint8_t* row = src_q8_0 + static_cast<std::size_t>(r) * static_cast<std::size_t>(nb) * 34u;
        uint8_t* qrow = qs_dst + static_cast<std::size_t>(r) * static_cast<std::size_t>(L.K);
        uint16_t* drow = d_dst + static_cast<std::size_t>(r) * static_cast<std::size_t>(nb);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + static_cast<std::size_t>(b) * 34u;
            std::memcpy(drow + b, blk, 2u);
            std::memcpy(qrow + static_cast<std::size_t>(b) * 32u, blk + 2u, 32u);
        }
    }
}

inline void unpack_q8_host(const PlanarLayout& L, const uint8_t* src_q8p, uint8_t* dst_q8_0) {
    const int nb = L.nblocks_per_row();
    const uint8_t* qs_src = src_q8p;
    const uint16_t* d_src = reinterpret_cast<const uint16_t*>(src_q8p + L.qs_bytes);
    for (int r = 0; r < L.N; ++r) {
        uint8_t* row = dst_q8_0 + static_cast<std::size_t>(r) * static_cast<std::size_t>(nb) * 34u;
        const uint8_t* qrow = qs_src + static_cast<std::size_t>(r) * static_cast<std::size_t>(L.K);
        const uint16_t* drow = d_src + static_cast<std::size_t>(r) * static_cast<std::size_t>(nb);
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = row + static_cast<std::size_t>(b) * 34u;
            std::memcpy(blk, drow + b, 2u);
            std::memcpy(blk + 2u, qrow + static_cast<std::size_t>(b) * 32u, 32u);
        }
    }
}

inline void pack_q4_host(const PlanarLayout& L, const uint8_t* src_q4_0, uint8_t* dst_q4p) {
    const int nb = L.nblocks_per_row();
    uint8_t* qs_dst = dst_q4p;
    uint16_t* d_dst = reinterpret_cast<uint16_t*>(dst_q4p + L.qs_bytes);
    for (int r = 0; r < L.N; ++r) {
        const uint8_t* row = src_q4_0 + static_cast<std::size_t>(r) * static_cast<std::size_t>(nb) * 18u;
        uint8_t* qrow = qs_dst + static_cast<std::size_t>(r) * static_cast<std::size_t>(L.K >> 1);
        uint16_t* drow = d_dst + static_cast<std::size_t>(r) * static_cast<std::size_t>(nb);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + static_cast<std::size_t>(b) * 18u;
            std::memcpy(drow + b, blk, 2u);
            std::memcpy(qrow + static_cast<std::size_t>(b) * 16u, blk + 2u, 16u);
        }
    }
}

inline void unpack_q4_host(const PlanarLayout& L, const uint8_t* src_q4p, uint8_t* dst_q4_0) {
    const int nb = L.nblocks_per_row();
    const uint8_t* qs_src = src_q4p;
    const uint16_t* d_src = reinterpret_cast<const uint16_t*>(src_q4p + L.qs_bytes);
    for (int r = 0; r < L.N; ++r) {
        uint8_t* row = dst_q4_0 + static_cast<std::size_t>(r) * static_cast<std::size_t>(nb) * 18u;
        const uint8_t* qrow = qs_src + static_cast<std::size_t>(r) * static_cast<std::size_t>(L.K >> 1);
        const uint16_t* drow = d_src + static_cast<std::size_t>(r) * static_cast<std::size_t>(nb);
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = row + static_cast<std::size_t>(b) * 18u;
            std::memcpy(blk, drow + b, 2u);
            std::memcpy(blk + 2u, qrow + static_cast<std::size_t>(b) * 16u, 16u);
        }
    }
}

// Zero-overhead tight in-place Q8_0 repack: [d:2B, qs:32B]*n_blocks -> [qs: n_blocks*32B | d: n_blocks*2B].
// Preserves exact byte size (n_blocks * 34 B, +0 MiB VRAM) while aligning every 32B weight row to 16B for LDG.128.
inline void pack_q8_0_tight_host(const uint8_t* src, uint8_t* dst, std::size_t n_blocks) {
    uint8_t* qs = dst;
    uint8_t* ds = dst + n_blocks * 32u;
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* s = src + b * 34u;
        ds[2 * b + 0] = s[0];
        ds[2 * b + 1] = s[1];
        std::memcpy(qs + b * 32u, s + 2u, 32u);
    }
}

inline void unpack_q8_0_tight_host(const uint8_t* src, uint8_t* dst, std::size_t n_blocks) {
    const uint8_t* qs = src;
    const uint8_t* ds = src + n_blocks * 32u;
    for (std::size_t b = 0; b < n_blocks; ++b) {
        uint8_t* d = dst + b * 34u;
        d[0] = ds[2 * b + 0];
        d[1] = ds[2 * b + 1];
        std::memcpy(d + 2u, qs + b * 32u, 32u);
    }
}

#if defined(__CUDACC__)
#include <cuda_runtime.h>

static __global__ void pack_q8_gpu_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ qs_dst,
                                          uint16_t* __restrict__ d_dst, int N, int nb) {
    const std::size_t total = static_cast<std::size_t>(N) * static_cast<std::size_t>(nb);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const uint8_t* blk = src + idx * 34u;
        d_dst[idx] = *reinterpret_cast<const uint16_t*>(blk);
        uint8_t* dst = qs_dst + idx * 32u;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            reinterpret_cast<uint16_t*>(dst)[i] = reinterpret_cast<const uint16_t*>(blk + 2u)[i];
        }
    }
}

static __global__ void unpack_q8_gpu_kernel(const uint8_t* __restrict__ qs_src, const uint16_t* __restrict__ d_src,
                                            uint8_t* __restrict__ dst, int N, int nb) {
    const std::size_t total = static_cast<std::size_t>(N) * static_cast<std::size_t>(nb);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        uint8_t* blk = dst + idx * 34u;
        *reinterpret_cast<uint16_t*>(blk) = d_src[idx];
        const uint8_t* src = qs_src + idx * 32u;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            reinterpret_cast<uint16_t*>(blk + 2u)[i] = reinterpret_cast<const uint16_t*>(src)[i];
        }
    }
}

static __global__ void pack_q4_gpu_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ qs_dst,
                                          uint16_t* __restrict__ d_dst, int N, int nb) {
    const std::size_t total = static_cast<std::size_t>(N) * static_cast<std::size_t>(nb);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const uint8_t* blk = src + idx * 18u;
        d_dst[idx] = *reinterpret_cast<const uint16_t*>(blk);
        uint8_t* dst = qs_dst + idx * 16u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            reinterpret_cast<uint16_t*>(dst)[i] = reinterpret_cast<const uint16_t*>(blk + 2u)[i];
        }
    }
}

static __global__ void unpack_q4_gpu_kernel(const uint8_t* __restrict__ qs_src, const uint16_t* __restrict__ d_src,
                                            uint8_t* __restrict__ dst, int N, int nb) {
    const std::size_t total = static_cast<std::size_t>(N) * static_cast<std::size_t>(nb);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        uint8_t* blk = dst + idx * 18u;
        *reinterpret_cast<uint16_t*>(blk) = d_src[idx];
        const uint8_t* src = qs_src + idx * 16u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            reinterpret_cast<uint16_t*>(blk + 2u)[i] = reinterpret_cast<const uint16_t*>(src)[i];
        }
    }
}

inline bool launch_pack_q8_gpu(const PlanarLayout& L, const void* d_src_q8_0, void* d_dst_q8p, cudaStream_t stream) {
    if (!L.valid() || L.elem_bits != 8) return false;
    const int nb = L.nblocks_per_row();
    const std::size_t total = static_cast<std::size_t>(L.N) * static_cast<std::size_t>(nb);
    const unsigned blocks = static_cast<unsigned>(total < 262144u ? ((total + 255u) / 256u) : 1024u);
    auto* base = static_cast<uint8_t*>(d_dst_q8p);
    pack_q8_gpu_kernel<<<blocks, 256u, 0, stream>>>(
        static_cast<const uint8_t*>(d_src_q8_0), base, reinterpret_cast<uint16_t*>(base + L.qs_bytes), L.N, nb);
    return true;
}

inline bool launch_unpack_q8_gpu(const PlanarLayout& L, const void* d_src_q8p, void* d_dst_q8_0, cudaStream_t stream) {
    if (!L.valid() || L.elem_bits != 8) return false;
    const int nb = L.nblocks_per_row();
    const std::size_t total = static_cast<std::size_t>(L.N) * static_cast<std::size_t>(nb);
    const unsigned blocks = static_cast<unsigned>(total < 262144u ? ((total + 255u) / 256u) : 1024u);
    const auto* base = static_cast<const uint8_t*>(d_src_q8p);
    unpack_q8_gpu_kernel<<<blocks, 256u, 0, stream>>>(
        base, reinterpret_cast<const uint16_t*>(base + L.qs_bytes), static_cast<uint8_t*>(d_dst_q8_0), L.N, nb);
    return true;
}

inline bool launch_pack_q4_gpu(const PlanarLayout& L, const void* d_src_q4_0, void* d_dst_q4p, cudaStream_t stream) {
    if (!L.valid() || L.elem_bits != 4) return false;
    const int nb = L.nblocks_per_row();
    const std::size_t total = static_cast<std::size_t>(L.N) * static_cast<std::size_t>(nb);
    const unsigned blocks = static_cast<unsigned>(total < 262144u ? ((total + 255u) / 256u) : 1024u);
    auto* base = static_cast<uint8_t*>(d_dst_q4p);
    pack_q4_gpu_kernel<<<blocks, 256u, 0, stream>>>(
        static_cast<const uint8_t*>(d_src_q4_0), base, reinterpret_cast<uint16_t*>(base + L.qs_bytes), L.N, nb);
    return true;
}

inline bool launch_unpack_q4_gpu(const PlanarLayout& L, const void* d_src_q4p, void* d_dst_q4_0, cudaStream_t stream) {
    if (!L.valid() || L.elem_bits != 4) return false;
    const int nb = L.nblocks_per_row();
    const std::size_t total = static_cast<std::size_t>(L.N) * static_cast<std::size_t>(nb);
    const unsigned blocks = static_cast<unsigned>(total < 262144u ? ((total + 255u) / 256u) : 1024u);
    const auto* base = static_cast<const uint8_t*>(d_src_q4p);
    unpack_q4_gpu_kernel<<<blocks, 256u, 0, stream>>>(
        base, reinterpret_cast<const uint16_t*>(base + L.qs_bytes), static_cast<uint8_t*>(d_dst_q4_0), L.N, nb);
    return true;
}

#endif  // __CUDACC__

}  // namespace planar
}  // namespace p100
