# `p100-kit` — Portable NVIDIA Tesla P100 (`sm_60`) Hardware Optimization Kit

Standalone, header-only Layer-1 toolkit targeting real Pascal GP100 (`sm_60`) silicon.
Depends only on C++20 and CUDA 12.x (`<cuda_runtime.h>`, `<cuda_fp16.h>`).
Carries zero AI-engine dependencies and distributes cleanly into `strata-p100`, `inkling2-p100`, `llama-p100`, `vllm-p100`, or custom CUDA extensions.

## Architecture: Hub-and-Spoke

- **Hub (`p100-kit`, Layer 1):** Single source of truth for GP100 hardware primitives, GEMM epilogues, quantized XMAD/HFMA2 kernels, FlashDecoding attention, and standalone GPU verification tests.
- **Spokes (`*-p100`, Layer 2):** Each AI engine fork vendors a tagged `p100-kit` release via `tools/sync_to_spoke.py` and enforces zero local drift with `tools/verify_vendored_kit.py`.

## Modules

| Header | Contents | GP100 (`sm_60`) Hardware Mechanism |
|---|---|---|
| `p100_kit/core/arch.h` | `is_sm60_arch`, GP100 silicon constants, `align_warp32_threads`, `snap_p100_sm_clock_mhz` | Runtime `sm_60` detection and discrete 13 MHz P100 application clock table (`715 MHz` HBM2) |
| `p100_kit/core/math_intrinsics.h` | `prmt`, `xmad2`, `xmad4`, `dp4a_xmad`, `s8x4_to_h2`, `s8_pair_to_h2_div128`, `u4_pair_to_h2`, `iq4nl_lut8_prmt`, `ld32_a2`, `load32_a2_funnel` | Full-rate 16-bit `XMAD` (`mad.wide.s16`) replacing slow `vmad.s32` emulation, PRMT 16-entry LUT, IEEE-754 FP16 bit-packers for native 18.7 TFLOPS `__hfma2` |
| `p100_kit/core/warp_ops.h` | `subwarp_sum<W>`, `subwarp_sum_i32<W>`, `warp32_max`, `reduce8_16`, `reduce12_16`, `swz_b32_u4` | Warp32 shuffle reductions, half-warp 8/12-head reduce-scatter, XOR-swizzled bank-conflict-free SMEM indexing |
| `p100_kit/gemm/bf16_compat.cuh` | `bf16_to_f16_sat`, `f32_to_f16_sat`, `widen_rows_f16_inplace` (+ generic fallback) | Feeds GP100 native FP16 `cublasHgemm` (2x FP32 rate) for aligned and arbitrary narrow shapes |
| `p100_kit/gemm/splitk_reduce.cuh` | `reduce_widen_f16_kernel<S>` + `launch_reduce_widen_f16<S>` | Vectorized Split-K FP16 partial reduction to FP32 |
| `p100_kit/quant/gguf_blocks.h` | `Q81Block`..`IQ4XSBlock`, `block_elems`, `block_bytes`, `row_bytes` | Exact ggml/GGUF binary layouts with compile-time size assertions |
| `p100_kit/quant/gguf_xmad_mmvq.cuh` | XOR-swizzled s16x2 SMEM stager, unified `row_dot<TYPE, NCOLS, TPR>`, persistent `mmvq_xmad_kernel`, `launch_mmvq` | Single-pass activation unpack into SMEM + full-rate `XMAD` across `Q8_0`, `Q4_0`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` |
| `p100_kit/quant/planar_layout.h` & `planar_repack.cuh` | `PlanarLayout`, `pack_q8_host`, `pack_q4_host`, `launch_pack_q8_gpu`, `launch_pack_q4_gpu` | Lossless 256B-aligned `Q8_P` / `Q4_P` planar split (`LDG.128` weight loads, zero funnel shifts) |
| `p100_kit/quant/planar_hfma2_gemv.cuh` | `q8p_hfma2_gemv_kernel`, `q4p_hfma2_gemv_kernel`, `launch_q8p_hfma2_gemv`, `launch_q4p_hfma2_gemv` | 18.7 TFLOPS GP100 native `__hfma2` + PRMT GEMV with exact `1/128` exponent scaling and FP32 block accumulation |
| `p100_kit/attn/hfma2_decode_attn.cuh` | `hfma2_decode_split_kernel`, `hfma2_decode_merge_kernel`, `launch_hfma2_decode_attn` | Split-K int8 KV FlashDecoding using `HFMA2` `Q.K` and tile-scale-normalized `HFMA2` `P.V` |

Umbrella headers: `p100_primitives.h`, `p100_gemm_epilogue.cuh`, `p100_gguf_dot.cuh`, `p100_planar.cuh`, `p100_attn.cuh`.

## Build and Test on Tesla P100 (`sm_60`)

Requires **CUDA 12.x** (tested on **CUDA 12.9**). CUDA 13+ dropped `sm_60` support.

```bash
CUDA_HOME=/usr/local/cuda-12.9
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DP100_KIT_BUILD_TESTS=ON \
  -DP100_KIT_BUILD_BENCH=ON
cmake --build build -j
ctest --test-dir build --output-on-failure -j1
./build/p100_bench_kernels
```

Validated on `hpz440` (Tesla P100-PCIE-16GB `sm_60`, 56 SMs @ `1328 MHz`, CUDA `12.9.86`, GCC `13.3.0`):
- **Tests:** `5/5 ctest PASS` (FP64-oracle parity across 7 GGUF formats + `multi_exact`, `Q8_P`/`Q4_P` bit-exact host/GPU round-trip + `HFMA2` GEMV, `BF16->FP16` + Split-K epilogues, `HFMA2` Split-K int8 attention `HD=128/256`, `G=4/8/12`).
- **Compiler & register audit:** `0` warnings (`-Wall -Wextra`), **`0` bytes spill stores / `0` bytes spill loads** across all kernels (`ptxas -v`).
- **Microbenchmark (`2048x2048`):** `HFMA2 Q8_P M=1: 0.010 ms (461.0 GB/s)`, `XMAD Q8_0 M=1: 0.015 ms (307.4 GB/s)`, `XMAD Q6_K M=1: 0.013 ms (266.8 GB/s)`, `XMAD Q4_K M=1: 0.011 ms (223.3 GB/s)`, `XMAD IQ4_NL M=1: 0.010 ms (244.9 GB/s)`, `HFMA2 Q4_P M=1: 0.009 ms (269.0 GB/s)`.

## Sync Into Any Spoke Repository

```bash
# Sync pinned kit into a spoke repo and generate P100_KIT_MANIFEST.json:
python3 tools/sync_to_spoke.py \
  --spoke /path/to/strata-p100 \
  --dest engine/include/p100_kit \
  --verifier tools/verify_p100_kit.py

# Verify zero local drift inside the spoke:
python3 /path/to/strata-p100/tools/verify_p100_kit.py \
  --dir /path/to/strata-p100/engine/include/p100_kit

# Fan out across all registered spokes:
./tools/fanout_sync.sh spokes.local.json --dry-run
```

## Portability Rules

1. Compile for real `sm_60` (`CMAKE_CUDA_ARCHITECTURES=60`) with CUDA 12.x. Never use CUDA 13+.
2. Include `*.cuh` kernel headers at file scope, never inside an anonymous namespace.
3. Keep launch block sizes multiples of 32 (warp32).
4. Never edit vendored files inside a spoke repo; commit fixes in `p100-kit`, validate on P100, tag, and sync.
5. Lock Tesla P100 clocks (`nvidia-smi -pm 1 && nvidia-smi -ac 715,1328`, or a valid 13 MHz step) for repeatable benchmarks.

## Attribution & License

Licensed under Apache-2.0 (see [LICENSE](LICENSE)).
GGUF block formats follow `ggml`/`llama.cpp` (MIT). Pascal GP100 XMAD, PRMT LUT, planar `Q8_P`/`Q4_P` HFMA2 GEMV, and HFMA2 int8 decode attention algorithms include techniques adapted with attribution from MIT-licensed `zzzprojectpage/P100-Strata-Special-Kernels` (MIT commits `<= eb3d2e4`, prior to later relicensing).
