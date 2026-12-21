// src/kernels/cuda/q8_sm60.cuh - Layer-2 Strata packed Q8_0 [qs | d] decode GEMV on Tesla P100 (sm_60).
//
// Delegates K-tiled XOR-swizzled SMEM HFMA2 and bit-exact XMAD GEMV directly to p100-kit
// (include/p100_kit/quant/planar_hfma2_gemv.cuh). Zero duplicate kernel code.
// Included by native_mmvq.cu inside namespace strata::kernels (p100_planar.cuh included at file scope).
#pragma once

#include "strata/core/emulate.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace q8sm60 {

constexpr int THREADS = 256;
constexpr std::size_t MAX_SMEM = 48 * 1024;   // Pascal workgroup shared memory limit
constexpr int MAX_COLS = 8;                   // columns per launch (9..16 run in passes)

inline std::size_t smem_bytes(int ncols, int n_in) {
#if defined(STRATA_EXPERIMENTAL_SM60) && !defined(__HIPCC__)
    const int nb = n_in / 32;
    const int tpr = (n_in >= 4096) ? 32 : (n_in >= 1024 ? 16 : 8);
    return p100::planar::q8_inplace_smem_bytes(ncols, p100::planar::q8_inplace_tile_b(nb, ncols, tpr));
#else
    return std::size_t(ncols) * std::size_t(n_in) + std::size_t(ncols) * std::size_t(n_in / 32) * sizeof(float);
#endif
}

inline std::size_t device_max_smem() {
    static std::size_t cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return MAX_SMEM;
    }
    if (cache[dev] == 0) {
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
            optin > int(MAX_SMEM)) {
            cache[dev] = std::size_t(optin);
        } else {
            cudaGetLastError();
            cache[dev] = MAX_SMEM;
        }
    }
    return cache[dev];
}

inline bool hfma2_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_Q8_SM60_HFMA2");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
        int dev = 0, maj = 0, mnr = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            return maj == 6 && mnr == 0;
        }
        return false;
    }();
    return on;
}

inline int blocks_per_sm() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_Q8_SM60_BPS");
        return e ? std::atoi(e) : 0;
    }();
    if (env > 0) return env;
    return 8;
}

inline int sm_count() {
    static int cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return 56;
    }
    if (cache[dev] == 0) {
        int n = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0) {
            cache[dev] = n;
        } else {
            cudaGetLastError();
            cache[dev] = 56;
        }
    }
    return cache[dev];
}

inline bool launch(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, int ncols,
                   cudaStream_t s) {
#if defined(STRATA_EXPERIMENTAL_SM60) && !defined(__HIPCC__)
    static bool said = false;
    const bool use_hfma2 = hfma2_on();
    if (!said) {
        said = true;
        std::fprintf(stderr, "strata q8_sm60: GP100 K-tiled Q8_0 [qs|d] %s GEMV active (p100-kit v%s)\n",
                     use_hfma2 ? "HFMA2" : "XMAD", P100_KIT_VERSION_STRING);
    }
    return p100::planar::launch_q8_inplace_gemv(qs, d, x, y, n_in, n_out, ncols, use_hfma2,
                                                sm_count() * blocks_per_sm(), s);
#else
    (void) qs; (void) d; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols; (void) s;
    return false;
#endif
}

// GGUF Q8_0 blocks (34 bytes, 2-byte aligned) -> packed [qs | d] planes on device.
__global__ void pack_kernel(const Q80Block* __restrict__ blocks, int8_t* __restrict__ qs, half* __restrict__ d,
                            std::size_t count) {
    const std::size_t b = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const Q80Block& src = blocks[b];
    const uint16_t* in = reinterpret_cast<const uint16_t*>(src.qs);
    uint16_t* out = reinterpret_cast<uint16_t*>(qs + b * 32);
#pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = in[i];
    d[b] = src.d;
}

}  // namespace q8sm60
