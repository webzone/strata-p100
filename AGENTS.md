# strata-p100 — Development Rules

Apply ASD-STE100 principles: short sentences, active voice, imperative mood, zero fluff.

This repository is the experimental NVIDIA Tesla P100 (`sm_60`, Pascal GP100) spoke fork of `Niko1221/Strata`, synchronized through `v0.2.36.1` (`69332f62e`, engine `0.1.88`).
The working branch is `p100`. `origin` is `webzone/strata-p100`. `upstream` is `Niko1221/Strata`.
Absorb upstream updates with reviewed merge commits. Never rebase published fork history or push to `upstream`.

1. **Read the device record before operating the machine.** The `hpz440` authority record is `/Users/chris/dev/local_devices/hpz440/README.md`. Use its documented `adminadmin@hpz440` SSH entry.
2. **Protect connectivity and live workloads.** Inspect GPU VRAM, RAM, disk, and `strata.service` before running builds or tests. Do not stop live production inference without owner approval. Keep Python dependencies inside `.venv`.
3. **Keep Layer-1 hardware primitives in `p100-kit`.** Never edit vendored files under `engine/include/p100_kit/` directly. Add reusable GP100 primitives, XMAD/HFMA2 kernels, and attention blocks in `webzone/p100-kit` first, validate on P100 (`ctest`), tag, and sync via `p100-kit/tools/sync_to_spoke.py`. Verify zero drift with `python3 tools/verify_p100_kit.py --dir engine/include/p100_kit`.
4. **Target real `sm_60` with CUDA 12.x.** Require `-DSTRATA_EXPERIMENTAL_SM60=ON` and `-DCMAKE_CUDA_ARCHITECTURES=60` with CUDA 12.x (tested: CUDA 12.9). CUDA 13+ dropped `sm_60`.
5. **Keep P100 fast paths opt-in.** `STRATA_KQ_DENSE_P100`, `STRATA_KQ_EXPERT_P100`, and `STRATA_Q8_SM60_HFMA2` default OFF. `STRATA_DP4A` uses bit-exact `p100::dp4a_xmad` on `sm_60` (`-DSTRATA_DP4A_VMAD=1` restores the slow `vmad` fallback).
6. **Guard single-instance memory on `hpz440`.** `hpz440` has 62 GiB RAM and 16 GiB VRAM. Running two Strata instances triggers OOM. Always use the `flock` + process + port + `MemAvailable` wrapper in `deploy/hpz440/`.
7. **Report evidence accurately.** Distinguish synthetic kernel parity from end-to-end model throughput. Label cold real prefill (`cached_tokens: 0`) separately from warm effective prompt acceptance.
8. **Carry no `.github/workflows/` files.** Drop upstream workflow files during merges.
9. **Test, document, commit, and push.** Update `docs/P100.md` and `README.md` with exact source versions, build commits, and raw measured outputs.
