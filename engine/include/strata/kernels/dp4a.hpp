// STRATA_DP4A(a, b, c): the signed four-lane byte dot product with an int32 accumulator, for device code, plus strata_spin_pause().
//
//   STRATA_DP4A(a, b, c) == c + sum over k = 0..3 of (signed byte k of a) * (signed byte k of b), modulo 2^32.
//
// Where the hardware has the instruction (CUDA compute capability >= 6.1, and HIP through hip_compat) it is __dp4a.  Below 6.1 the
// same value is formed in registers: each operand byte is sign-extended, multiplied, and the four products are added to c.  The
// operands are plain values, so a and b may be the same register and c may share a register with either of them.
//
#pragma once

#include <cstdint>

#if defined(STRATA_HIP_GFX906)
#include <cuda_runtime.h>   // the HIP compat layer: __dp4a, __nanosleep
#elif defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_DP4A_VMAD)
#include "p100_kit/core/math_intrinsics.h"
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 610)

// Software fallback for sm_60 and older: four chained PTX `vmad` instructions (kept for -DSTRATA_DP4A_VMAD A/B).
__device__ __forceinline__ int strata_dp4a(const int a, const int b, const int c) {
    int r;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    asm("vmad.s32.s32.s32 %0, %1.b1, %2.b1, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    asm("vmad.s32.s32.s32 %0, %1.b2, %2.b2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    asm("vmad.s32.s32.s32 %0, %1.b3, %2.b3, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    return r;
}
#if defined(STRATA_DP4A_VMAD)
#define STRATA_DP4A(a, b, c) strata_dp4a((a), (b), (c))
#else
// Default on GP100 (sm_60): Layer-1 p100-kit PRMT sign-extend + 4x full-rate 16-bit XMAD (bit-exact mod 2^32).
#define STRATA_DP4A(a, b, c) p100::dp4a_xmad((a), (b), (c))
#endif

#else

#define STRATA_DP4A(a, b, c) __dp4a((a), (b), (c))

#endif

// Yield the thread while a flag is polled.  Below compute capability 7.0 there is no sleep instruction and a plain spin is correct.
__device__ __forceinline__ void strata_spin_pause() {
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700))
    __nanosleep(100);   // every target but CUDA below 7.0 (HIP's compat layer has __nanosleep too)
#endif
}
