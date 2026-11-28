# Tasks

## 1. Host side

- [x] 1.1 Add `src/hc.rs`: random mixer operands and an f64 reference of `GatedResidual` with the fork's BF16 rounding points (combine, grouped norm, merged down, scaled SiLU with divisor `hc_count`, rounded up logits, gated mean). Verify: `tests/hc.rs` recomputes each stage on a small mixer, with and without a combine.

## 2. Planner

- [x] 2.1 Add `HcGemv` and `plan_gemv_hc` for `hc_down_inject`, `hc_down_final` and `hc_up` (8 warps; down grid (ceil(N/8), streams) with its workspace and counters; up grid ceil(hidden/8)). Verify: `tests/hc.rs` checks the Flash Next grids, workspace and counters; the golden BF16 plans are unchanged.
- [x] 2.2 Fold `hc_combine_norm` and `hc_final_norm` into the down op classes with the same bytes, and name the HyperConnection kernels in the hybrid plan note. Verify: `tests/hc.rs` and `tests/flash_next.rs` (26 op classes, 1,283.2 MB of HyperConnection, 7.338 GB per token).

## 3. Codegen

- [x] 3.1 Add the `HC_DOWN` and `HC_UP` templates (design decisions 2 and 3) and generate them for every HC plan. Verify: `tests/flash_next.rs` checks the eleven generated Flash Next kernels, the HC grids and argument counts, and that the MXFP8-experts and all-BF16 hybrids generate the HC kernels.
- [x] 3.2 Check the planned-only refusal on an all-planned manifest. Verify: `tests/flash_next.rs`.

## 4. Verification on the GPU

- [x] 4.1 Add the HC checks to `verify::gemvs` (with and without combine, four inputs over the same counters, bitwise replay over a NaN sentinel; up from reference inputs). Verify on spark-5: all three HC kernels pass below 1/64 and both down kernels replay bitwise identically.
- [x] 4.2 Add `--bench` timing per kernel and the `hc_mixer` row (down then up back to back, against 1.15 x weights / 245 GB/s). Verify on spark-5 with `verify configs/qwen3.8-flash-next-nvfp4.json --bench`, and record the host, CUDA version, per-kernel and per-mixer times, and register counts in the PR.

## 5. Docs and checks

- [x] 5.1 Update `README.md` (generated kernels, measured numbers). Verify: `grep -n -i hyperconnection README.md`.
- [x] 5.2 Run `tools/code-factory/verify.sh` on macOS, and `cargo test --release` plus `cargo check --features cuda` on spark-5, plus regression `verify` runs for Llama 3.1 8B and Qwen3-30B-A3B NVFP4. Verify: all pass, with counts recorded in the PR.
