// p100_kit/core/arch.h - Host-safe architecture detection and Pascal GP100 (sm_60) silicon constants.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define P100_HD __host__ __device__
#else
#define P100_HD
#endif

namespace p100 {

constexpr int kComputeMajor     = 6;
constexpr int kComputeMinor     = 0;
constexpr int kComputeCap       = 60;
constexpr int kWarpSize         = 32;
constexpr int kDefaultSMCount   = 56;                 // Tesla P100 PCIe/SXM2 (GP100)
constexpr std::size_t kSmemPerSMBytes    = 64u * 1024u;
constexpr std::size_t kSmemPerBlockBytes = 48u * 1024u;
constexpr std::size_t kL2CacheBytes      = 4u * 1024u * 1024u;
constexpr int kHbm2MemClockMHz           = 715;       // Fixed HBM2 memory clock on Tesla P100
constexpr int kMaxBoostClockMHz          = 1328;      // Tesla P100 PCIe 16GB boost cap

// Exact runtime compute-capability check for Pascal GP100 (sm_60).
// GP100 lacks native __dp4a (added in sm_61) and Tensor Cores (added in sm_70),
// but provides full-rate 16-bit XMAD and 2x-rate FP16 HFMA2 (18.7-21.2 TFLOPS).
constexpr bool is_sm60_arch(int major, int minor) noexcept {
    return major == kComputeMajor && minor == kComputeMinor;
}

// Round a requested launch thread count up to a warp32 multiple, clamped to [32, max_threads].
constexpr unsigned align_warp32_threads(unsigned n, unsigned max_threads = 512u) noexcept {
    const unsigned rounded = (n + 31u) & ~31u;
    const unsigned floored = rounded < 32u ? 32u : rounded;
    return floored > max_threads ? max_threads : floored;
}

// Snap a desired SM application clock (MHz) downward to a valid Tesla P100 PCIe step.
// NVIDIA's `nvidia-smi -ac 715,<sm>` rejects arbitrary round values outside the discrete table.
inline int snap_p100_sm_clock_mhz(int requested_mhz) noexcept {
    static constexpr int kValidClocks[] = {
        544, 556, 569, 582, 594, 607, 620, 632, 645, 658, 670, 683, 696, 708, 721, 734,
        746, 759, 772, 784, 797, 810, 822, 835, 847, 860, 873, 885, 898, 911, 923, 936,
        949, 961, 974, 987, 999, 1012, 1025, 1037, 1050, 1063, 1075, 1088, 1101, 1113,
        1126, 1139, 1151, 1164, 1177, 1189, 1202, 1215, 1227, 1240, 1252, 1265, 1278,
        1290, 1303, 1316, 1328
    };
    int best = kValidClocks[0];
    for (int clk : kValidClocks) {
        if (clk <= requested_mhz) best = clk;
        else break;
    }
    return best;
}

}  // namespace p100
