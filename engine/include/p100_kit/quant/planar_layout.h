// p100_kit/quant/planar_layout.h - Lossless 256B-aligned planar Q8_P and Q4_P weight geometry for GP100 (sm_60).
//
// Separates quantized payloads (qs) from FP16 block scales (d) so every weight load on GP100 is a
// 16-byte aligned LDG.128 (Q8_P) or 8-byte aligned LDG.64 (Q4_P) with zero funnel shifts.
// Adapted from MIT-licensed P100-Strata-Special-Kernels (<= eb3d2e4).
#pragma once

#include "../core/arch.h"

#include <cstddef>
#include <cstdint>

namespace p100 {
namespace planar {

constexpr std::size_t kPlaneAlign = 256u;

struct PlanarLayout {
    int N = 0;                  // output rows
    int K = 0;                  // input columns (multiple of 32)
    int elem_bits = 0;          // 8 (Q8_P) or 4 (Q4_P)
    std::size_t qs_bytes = 0;   // 256B-aligned payload plane size
    std::size_t d_bytes = 0;    // FP16 scale plane size (N * (K/32) * 2)
    std::size_t total_bytes = 0;

    P100_HD constexpr bool valid() const noexcept {
        return N > 0 && K >= 32 && (K % 32) == 0 && (elem_bits == 4 || elem_bits == 8);
    }

    P100_HD constexpr int nblocks_per_row() const noexcept { return K >> 5; }
    P100_HD constexpr std::size_t qs_row_bytes() const noexcept {
        return elem_bits == 8 ? static_cast<std::size_t>(K) : static_cast<std::size_t>(K >> 1);
    }
};

P100_HD constexpr std::size_t align_up(std::size_t v, std::size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

P100_HD constexpr PlanarLayout make_q8p_layout(int N, int K) noexcept {
    PlanarLayout L{};
    L.N = N;
    L.K = K;
    L.elem_bits = 8;
    L.qs_bytes = align_up(static_cast<std::size_t>(N) * static_cast<std::size_t>(K), kPlaneAlign);
    L.d_bytes = static_cast<std::size_t>(N) * static_cast<std::size_t>(K >> 5) * sizeof(uint16_t);
    L.total_bytes = L.qs_bytes + L.d_bytes;
    return L;
}

P100_HD constexpr PlanarLayout make_q4p_layout(int N, int K) noexcept {
    PlanarLayout L{};
    L.N = N;
    L.K = K;
    L.elem_bits = 4;
    L.qs_bytes = align_up(static_cast<std::size_t>(N) * static_cast<std::size_t>(K >> 1), kPlaneAlign);
    L.d_bytes = static_cast<std::size_t>(N) * static_cast<std::size_t>(K >> 5) * sizeof(uint16_t);
    L.total_bytes = L.qs_bytes + L.d_bytes;
    return L;
}

}  // namespace planar
}  // namespace p100
