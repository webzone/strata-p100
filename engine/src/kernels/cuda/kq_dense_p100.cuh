// src/kernels/cuda/kq_dense_p100.cuh - Layer-2 Strata dispatcher for Tesla P100 (sm_60) dense decode MMVQ & HFMA2 GEMV.
//
// Opt-in via STRATA_KQ_DENSE_P100=1 (default OFF; upstream kernels stay byte-identical when unset).
// Delegates all GGUF s16x2 SMEM staging, zero-spill XMAD dot math, and planar Q8_P HFMA2 GEMV
// to the vendored Layer-1 hardware kit in include/p100_kit/.
#pragma once

#if defined(STRATA_EXPERIMENTAL_SM60) && !defined(__HIPCC__)

// Requires "p100_kit/p100_gguf_dot.cuh" and "p100_kit/p100_planar.cuh" included at file scope by native_mmvq.cu.
#include <cstdio>
#include <cstdlib>

namespace kq_p100 {

inline int sm_count() {
    static int cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return p100::kDefaultSMCount;
    }
    if (cache[dev] == 0) {
        int n = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0) cache[dev] = n;
        else { (void) cudaGetLastError(); cache[dev] = p100::kDefaultSMCount; }
    }
    return cache[dev];
}

inline bool is_current_sm60() {
    static int cache[64] = {};   // 0 unknown, 1 yes, -1 no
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

inline int blocks_per_sm() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_KQ_DENSE_P100_BPSM");
        const int x = v ? std::atoi(v) : 0;
        return x > 0 ? x : 4;
    }();
    return env;
}

inline int mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_KQ_DENSE_P100");
        if (v == nullptr || v[0] == '\0') v = std::getenv("STRATA_KQ_DENSE_SM60");
        const int x = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
        if (x == 1)
            std::fprintf(stderr, "strata kq_p100: GP100 sm_60 XMAD dense MMVQ active "
                                 "(STRATA_KQ_DENSE_P100=1; p100-kit v%s, sm_60 runtime-gated)\n",
                         P100_KIT_VERSION_STRING);
        else if (x >= 2)
            std::fprintf(stderr, "strata kq_p100: GP100 XMAD dense MMVQ active "
                                 "(STRATA_KQ_DENSE_P100=%d; p100-kit v%s, force-all supported formats)\n",
                         x, P100_KIT_VERSION_STRING);
        return x;
    }();
    return m;
}

inline bool q8_hfma2_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q8_SM60_HFMA2");
        const bool yes = v != nullptr && v[0] != '\0' && std::atoi(v) > 0;
        if (yes)
            std::fprintf(stderr, "strata kq_p100: GP100 planar Q8_P HFMA2 f32 GEMV active "
                                 "(STRATA_Q8_SM60_HFMA2=1; p100-kit v%s)\n",
                         P100_KIT_VERSION_STRING);
        return yes;
    }();
    return on;
}

inline bool type_supported(int ggml_type) noexcept {
    switch (ggml_type) {
        case p100::gguf::kTypeQ4_0:
        case p100::gguf::kTypeQ8_0:
        case p100::gguf::kTypeQ4_K:
        case p100::gguf::kTypeQ5_K:
        case p100::gguf::kTypeQ6_K:
        case p100::gguf::kTypeIQ4_NL:
        case p100::gguf::kTypeIQ4_XS: return true;
        default: return false;
    }
}

inline bool active_for_device() {
    const int m = mode();
    if (m <= 0) return false;
    return m >= 2 || is_current_sm60();
}

inline bool will_take(int ggml_type, int n_out) {
    if (!active_for_device() || !type_supported(ggml_type)) return false;
    return n_out >= 1;
}

template <int TYPE>
inline bool launch(const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!active_for_device()) return false;
    return p100::gguf::launch_mmvq<TYPE>(w, x_q8_1, y, n_in, n_out, ncols,
                                         sm_count() * blocks_per_sm(), static_cast<cudaStream_t>(stream));
}

inline bool launch_by_type(int ggml_type, const void* w, const void* x_q8_1, float* y,
                           int n_in, int n_out, int ncols, void* stream) {
    if (!active_for_device()) return false;
    switch (ggml_type) {
        case p100::gguf::kTypeQ4_0:   return launch<p100::gguf::kTypeQ4_0>(w, x_q8_1, y, n_in, n_out, ncols, stream);
        case p100::gguf::kTypeQ8_0:   return launch<p100::gguf::kTypeQ8_0>(w, x_q8_1, y, n_in, n_out, ncols, stream);
        case p100::gguf::kTypeIQ4_NL: return launch<p100::gguf::kTypeIQ4_NL>(w, x_q8_1, y, n_in, n_out, ncols, stream);
        case p100::gguf::kTypeQ4_K:   return launch<p100::gguf::kTypeQ4_K>(w, x_q8_1, y, n_in, n_out, ncols, stream);
        case p100::gguf::kTypeQ5_K:   return launch<p100::gguf::kTypeQ5_K>(w, x_q8_1, y, n_in, n_out, ncols, stream);
        case p100::gguf::kTypeQ6_K:   return launch<p100::gguf::kTypeQ6_K>(w, x_q8_1, y, n_in, n_out, ncols, stream);
        case p100::gguf::kTypeIQ4_XS: return launch<p100::gguf::kTypeIQ4_XS>(w, x_q8_1, y, n_in, n_out, ncols, stream);
        default: return false;
    }
}

// Direct FP32 -> planar Q8_P HFMA2 GEMV on Strata's packed Q8_0 registry (skips Q8_1 quantization on GP100).
inline bool launch_q8_packed_hfma2_f32(const int8_t* qs, const half* d, const float* x, float* y,
                                       int n_in, int n_out, int ncols, void* stream) {
    if (!q8_hfma2_enabled() || !is_current_sm60()) return false;
    if (n_in < 32 || (n_in % 32) != 0 || n_out < 1 || ncols < 1) return false;
    const auto* d_u16 = reinterpret_cast<const uint16_t*>(d);
    const unsigned grid = static_cast<unsigned>((n_out + 7) / 8);
    const auto s = static_cast<cudaStream_t>(stream);
    for (int m = 0; m < ncols; m += 6) {
        const int nm = (ncols - m < 6) ? (ncols - m) : 6;
        const float* xm = x + static_cast<std::size_t>(m) * static_cast<std::size_t>(n_in);
        float* ym = y + static_cast<std::size_t>(m) * static_cast<std::size_t>(n_out);
        switch (nm) {
            case 1: p100::planar::q8p_hfma2_gemv_kernel<float, 1><<<grid, 128u, 0, s>>>(xm, qs, d_u16, ym, n_out, n_in); break;
            case 2: p100::planar::q8p_hfma2_gemv_kernel<float, 2><<<grid, 128u, 0, s>>>(xm, qs, d_u16, ym, n_out, n_in); break;
            case 3: p100::planar::q8p_hfma2_gemv_kernel<float, 3><<<grid, 128u, 0, s>>>(xm, qs, d_u16, ym, n_out, n_in); break;
            case 4: p100::planar::q8p_hfma2_gemv_kernel<float, 4><<<grid, 128u, 0, s>>>(xm, qs, d_u16, ym, n_out, n_in); break;
            case 5: p100::planar::q8p_hfma2_gemv_kernel<float, 5><<<grid, 128u, 0, s>>>(xm, qs, d_u16, ym, n_out, n_in); break;
            default: p100::planar::q8p_hfma2_gemv_kernel<float, 6><<<grid, 128u, 0, s>>>(xm, qs, d_u16, ym, n_out, n_in); break;
        }
    }
    return true;
}

}  // namespace kq_p100

#endif  // STRATA_EXPERIMENTAL_SM60 && !__HIPCC__
