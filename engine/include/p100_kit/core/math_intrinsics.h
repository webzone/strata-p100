// p100_kit/core/math_intrinsics.h - Pascal GP100 (sm_60) PRMT, XMAD, HFMA2 bit-packers, LUT, and unaligned loads.
//
// Algorithmic techniques adapted with attribution from MIT-licensed ggml/llama.cpp and
// zzzprojectpage/P100-Strata-Special-Kernels (MIT commits <= eb3d2e4).
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace p100 {

// ---- Byte permute (single-instruction PRMT on Pascal) ---------------------------------------------------
static __device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

// ---- Full-rate 16-bit signed XMAD dot products (mad.wide.s16) -------------------------------------------
// Accumulates (s16)a.lo * (s16)b.lo + (s16)a.hi * (s16)b.hi into int32 c.
static __device__ __forceinline__ int xmad2(uint32_t a, uint32_t b, int c) {
    int r;
    asm("{\n\t"
        ".reg .s16 a0, a1, b0, b1;\n\t"
        "mov.b32 {a0, a1}, %1;\n\t"
        "mov.b32 {b0, b1}, %2;\n\t"
        "mad.wide.s16 %0, a0, b0, %3;\n\t"
        "mad.wide.s16 %0, a1, b1, %0;\n\t"
        "}"
        : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// Accumulates 8 signed int16 products (4 pairs) against uint4 xv into int32 c.
static __device__ __forceinline__ int xmad4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint4 xv, int c) {
    c = xmad2(w0, xv.x, c);
    c = xmad2(w1, xv.y, c);
    c = xmad2(w2, xv.z, c);
    c = xmad2(w3, xv.w, c);
    return c;
}

// Sign-extend bytes {0, 2} or {1, 3} of packed int8x4 into signed int16x2 via single PRMT.
static __device__ __forceinline__ uint32_t s8_even_to_s16x2(uint32_t v) { return prmt(v, 0u, 0xA280u); }
static __device__ __forceinline__ uint32_t s8_odd_to_s16x2(uint32_t v)  { return prmt(v, 0u, 0xB391u); }

// Bit-exact sm_60 signed 4-way int8 dot product: PRMT sign-extend + 4x full-rate mad.wide.s16 (XMAD).
// Beats 4x vmad.s32 emulation on GP100 and matches __dp4a(a, b, c) modulo 2^32 for all inputs.
static __device__ __forceinline__ int dp4a_xmad(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const uint32_t ae = s8_even_to_s16x2(static_cast<uint32_t>(a));
    const uint32_t ao = s8_odd_to_s16x2(static_cast<uint32_t>(a));
    const uint32_t be = s8_even_to_s16x2(static_cast<uint32_t>(b));
    const uint32_t bo = s8_odd_to_s16x2(static_cast<uint32_t>(b));
    return xmad2(ao, bo, xmad2(ae, be, c));
#endif
}

// ---- IEEE-754 FP16 bit-packers (feed GP100's 18.7 TFLOPS native __hfma2 directly) -----------------------
// Convert 4 packed signed int8 bytes in `u` into two exact __half2 vectors in [-128.0 .. +127.0].
// Uses bias +1024 (0x6400) + 128 (XOR 0x80) = +1152 (0x6480), subtracting 1152.0 via __hadd2(..., -1152.0).
static __device__ __forceinline__ void s8x4_to_h2(uint32_t u, __half2& lo, __half2& hi) {
    const uint32_t x = u ^ 0x80808080u;
    const uint32_t a = prmt(x, 0x64006400u, 0x5150u);
    const uint32_t b = prmt(x, 0x64006400u, 0x5352u);
    const __half2 neg_bias = __halves2half2(__ushort_as_half(0xE480u), __ushort_as_half(0xE480u));  // -1152.0
    lo = __hadd2(*reinterpret_cast<const __half2*>(&a), neg_bias);
    hi = __hadd2(*reinterpret_cast<const __half2*>(&b), neg_bias);
}

// Convert 4 packed signed int8 bytes in `u` into two exact __half2 vectors in [-1.0 .. +127/128] (s / 128.0).
// Uses bias +8.0 (0x4800) + 1.0 (XOR 0x80) = +9.0 (0x4880), subtracting 9.0 via __hsub2.
static __device__ __forceinline__ void s8x4_to_h2_div128(uint32_t u, __half2& lo, __half2& hi) {
    const uint32_t x = u ^ 0x80808080u;
    const uint32_t a = prmt(x, 0x48004800u, 0x5150u);
    const uint32_t b = prmt(x, 0x48004800u, 0x5352u);
    const uint32_t c9_u = 0x48804880u;   // +9.0h
    const __half2 c9 = *reinterpret_cast<const __half2*>(&c9_u);
    lo = __hsub2(*reinterpret_cast<const __half2*>(&a), c9);
    hi = __hsub2(*reinterpret_cast<const __half2*>(&b), c9);
}

// Convert two XOR-0x80-biased int8 values in low bytes of each 16-bit lane (`pair_lo16`)
// into exact FP16 (s / 128.0) in [-1.0 .. +127/128]. Safe for long __hfma2 chains without FP16 overflow.
static __device__ __forceinline__ __half2 s8_pair_to_h2_div128(uint32_t pair_lo16) {
    const uint32_t bits = pair_lo16 | 0x48004800u;   // FP16 8.0 + u/128
    const __half2 h = *reinterpret_cast<const __half2*>(&bits);
    return __hsub2(h, __float2half2_rn(9.0f));
}

// ---- I-quant sign unpacking and branchless 4-lane byte negation (IQ2_XXS / IQ2_XS / IQ3_XXS / IQ3_S / IQ2_S) --
// Unpacks 7-bit sign code `s` into an even-parity 8-bit sign mask broadcast across all 4 bytes (`s8 * 0x01010101u`).
// Matches GGML's unpack_ksigns(v) so (sg & 0x08040201u) and (sg & 0x80402010u) test bits 0..3 and 4..7 per byte lane.
static __device__ __forceinline__ uint32_t unpack_ksigns_u8(uint8_t s) {
    const uint32_t v = static_cast<uint32_t>(s) & 0x7Fu;
    const uint32_t s8 = v | ((static_cast<uint32_t>(__popc(v)) & 1u) << 7);
    return s8 * 0x01010101u;
}

// Branchless 4-lane signed byte negation: negates lane i iff byte i of `mask_nonzero` is non-zero.
static __device__ __forceinline__ uint32_t apply_iq_signs4(uint32_t grid4, uint32_t mask_nonzero) {
    const uint32_t m = static_cast<uint32_t>(__vcmpne4(static_cast<int>(mask_nonzero), 0));
    return static_cast<uint32_t>(__vsub4(static_cast<int>(grid4 ^ m), static_cast<int>(m)));
}

// Zero-padding XOR-swizzled uint4 SMEM slot index for 32-elem block `lb` and chunk `i` (0..3).
// Eliminates 32-bank conflicts on 128-bit LDS.128 without extra shared memory padding.
static __device__ __forceinline__ int swz_b32_u4_4(int lb, int i) {
    return lb * 4 + (i ^ ((lb >> 1) & 3));
}

// Convert two 4-bit unsigned nibbles in low bytes of each 16-bit lane (`pair_lo16`)
// into exact FP16 (q - 8) in [-8.0 .. +7.0].
static __device__ __forceinline__ __half2 u4_pair_to_h2(uint32_t pair_lo16) {
    const uint32_t bits = pair_lo16 | 0x64006400u;   // FP16 1024.0 + q
    const __half2 h = *reinterpret_cast<const __half2*>(&bits);
    return __hsub2(h, __float2half2_rn(1032.0f));
}

// ---- PRMT 16-entry LUT for GGUF IQ4_NL ------------------------------------------------------------------
// Maps 8 packed 4-bit nibbles in `q4` (low nibble = bytes 0,2,4,6; high nibble = bytes 1,3,5,7 in GGUF nibble pairs)
// through kvalues_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}.
// Output:
//   t0_out bytes [0..3] = lut[q4 nibbles 0..3] (low/hi of bytes 0,1)
//   t1_out bytes [0..3] = lut[q4 nibbles 4..7] (low/hi of bytes 2,3)
static __device__ __forceinline__ void iq4nl_lut8_prmt(uint32_t q4, uint32_t& t0_out, uint32_t& t1_out) {
    constexpr uint32_t T0 = 0xBFAD9881u;   // {-127, -104, -83, -65}
    constexpr uint32_t T1 = 0xF6EADDCFu;   // {-49, -35, -22, -10}
    constexpr uint32_t T2 = 0x26190D01u;   // {1, 13, 25, 38}
    constexpr uint32_t T3 = 0x71594535u;   // {53, 69, 89, 113}
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t qx = q4 ^ 0x88888888u;
    t0_out = prmt(prmt(T0, T1, q4), prmt(T2, T3, qx), sel);
    t1_out = prmt(prmt(T0, T1, q4 >> 16), prmt(T2, T3, qx >> 16), sel >> 16);
}

// Lookup 4 low-nibble indices stored in bytes [0..3] of `nibs` into int8x4 (matches gfx906::iq4nl_lut4).
static __device__ __forceinline__ int iq4nl_lut4_prmt(uint32_t nibs) {
    constexpr uint32_t T0 = 0xBFAD9881u;
    constexpr uint32_t T1 = 0xF6EADDCFu;
    constexpr uint32_t T2 = 0x26190D01u;
    constexpr uint32_t T3 = 0x71594535u;
    const uint32_t sel4 = (nibs & 0x0Fu) | ((nibs >> 4) & 0xF0u) | ((nibs >> 8) & 0xF00u) | ((nibs >> 12) & 0xF000u);
    const uint32_t sel_hi = 0x3210u | ((sel4 & 0x8888u) >> 1);
    return static_cast<int>(prmt(prmt(T0, T1, sel4), prmt(T2, T3, sel4 ^ 0x8888u), sel_hi));
}

// ---- Vectorized and 2-byte-aligned read-only cache loaders (__ldg + funnel shift) -----------------------
static __device__ __forceinline__ uint32_t ld32_a2(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    const uint32_t lo = __ldg(q);
    if ((a & 2u) == 0u) return lo;
    const uint32_t hi = __ldg(q + 1);
    return __funnelshift_r(lo, hi, 16u);
}

static __device__ __forceinline__ void load32_a16(const uint8_t* p, uint32_t (&w)[8]) {
    const uint4 a = __ldg(reinterpret_cast<const uint4*>(p));
    const uint4 b = __ldg(reinterpret_cast<const uint4*>(p + 16));
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
    w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
}

static __device__ __forceinline__ void load32_a8(const uint8_t* p, uint32_t (&w)[8]) {
    const uint2* q = reinterpret_cast<const uint2*>(p);
    const uint2 a = __ldg(q), b = __ldg(q + 1), c = __ldg(q + 2), d = __ldg(q + 3);
    w[0] = a.x; w[1] = a.y; w[2] = b.x; w[3] = b.y;
    w[4] = c.x; w[5] = c.y; w[6] = d.x; w[7] = d.y;
}

// Branchless 2-byte-aligned 32-byte load via __funnelshift_r (safe whenever >= 2 trailing bytes are readable,
// e.g., Q6_K ql[0..127] and qh[128..191] inside 210-byte Q6KBlock).
static __device__ __forceinline__ void load32_a2_funnel(const uint8_t* p, uint32_t (&w)[8]) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    const uint32_t sh = (static_cast<uint32_t>(a) & 2u) * 8u;   // 0 or 16
    uint32_t prev = __ldg(q);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t next = __ldg(q + i + 1);
        w[i] = __funnelshift_r(prev, next, sh);
        prev = next;
    }
}

}  // namespace p100

#endif  // __CUDACC__
