# Tasks

## 1. Host side

- [x] 1.1 Add `src/gdn.rs`: the conv step, random operands and an f64 reference of the fork's decode path (L2 norms with eps inside the root, q scaled by DK^-1/2, gates with softplus linear above 20, delta rule, BF16 `o`, gated RMSNorm with `sigmoid(z)`). Verify: `tests/gdn.rs` recomputes the conv, one head of a small layer step by step, and the softplus threshold.

## 2. Planner

- [x] 2.1 Add `GdnPlan` and `plan_gdn` (key head 128, value head a multiple of 16 up to 256, conv kernel 4, value heads a multiple of key heads, a generated fused MXFP8 `gdn_in_proj`). Verify: `tests/gdn.rs` checks the Flash Next plan, and that each broken precondition and unfused projections leave the GDN ops planned.
- [x] 2.2 Fold `gdn_conv1d` into `gdn_in_proj` and `gdn_gated_norm` into `gdn_recurrence` when planned, and name the GDN kernels in the hybrid note. Verify: `tests/flash_next.rs` (24 op classes, the same decode bytes, the folded bytes).

## 3. Codegen

- [x] 3.1 Give `GEMV_MX8` a conv epilogue for `gemv_gdn_in_proj` (decision 1) and add the `GDN_REC` template (decisions 2 and 3). Verify: `tests/flash_next.rs` checks the seventeen generated kernels, the `gemv_gdn_in_proj` arguments, the `gdn_recurrence` grid and block, and the template constants.

## 4. Verification on the GPU

- [x] 4.1 Run the MXFP8 checks on `gemv_gdn_in_proj` with the q, k and v projections read from the conv state, and add the three-step conv check (two steps in place, one into a second slot). Verify on spark-5: both pass below 1/64, with the state shift exact.
- [x] 4.2 Add the 1,000-step `gdn_recurrence` check (every step's output, drift at steps 1, 10, 100 and 1,000 with every sample counting, a two-slot first step, inputs packed 16-byte aligned, single steps from 2^126, cancellation and 2^80 states, and an error when the kernel is missing) and its `--bench` timing over rotated states. Verify on spark-5 with `verify configs/qwen3.8-flash-next-nvfp4.json --bench`, and record the host, CUDA version, errors, drift, times and register counts in the PR.

## 5. Docs and checks

- [x] 5.1 Update `README.md` (generated kernels, measured numbers). Verify: `grep -n -i "deltanet" README.md`.
- [x] 5.2 Run `tools/code-factory/verify.sh` on macOS, `cargo test --release` on spark-5, and regression `verify` runs for Llama 3.1 8B and Qwen3-30B-A3B NVFP4. Verify: all pass, with counts recorded in the PR.
