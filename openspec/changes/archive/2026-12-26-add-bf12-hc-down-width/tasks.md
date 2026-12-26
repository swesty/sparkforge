# Tasks

## 1. Codegen: the 12-bit HyperConnection down width kernel

- [x] 1.1 Turn `HC_DOWN_ROWS` into a template with `@BF12NS@`, `@WPARAMS@` and `@WLOAD@` (design D2). Add the 12-bit fill: `HC_DOWN_BF12`'s preamble, parameters and by-thread loads, plus D1's once-per-launch `decode8` into packed `uint4 w[S]` before `pdl_entry()`. `hc_width_source` picks the 12-bit fill when the linear is packed. Verify: `cargo test` passes.
- [x] 1.2 Check that the BF16 fill is unchanged: generate Flash Next with `--bf16-storage checkpoint --verify-rows 2,3,4,5,6,7,8` on main `e9acd18` and on the branch, and diff `model.cu`. Verify: no difference.
- [x] 1.3 In `width_kernels`, drop the `planned` branch for a packed HC down linear and accept `HC_DOWN_BF12_ARGS` as its M = 1 arguments. Remove the `plan.rs` note "… stays planned: … no 12-bit HyperConnection down width kernel yet". A packed linear without `hc_bf12_generated` keeps `planned` widths. Replace `a_12_bit_hyperconnection_down_width_is_listed_as_planned` with a test that, under `auto`, `gemv_hc_down_inject_m5` and `_final_m5` are `generated` with `HC_DOWN_BF12_ARGS`, the source contains `decode8`, there is no "stays planned: hc_down" note, and checkpoint storage still generates the BF16 variants with `HC_DOWN_ARGS`. Verify: `cargo test`.
- [x] 1.4 Compile check on spark-5, CPU only (no lane stop): sync the branch with `tools/spark-sync.sh SHA-1322`, emit `model.cu`, and run `nvcc -arch=sm_121a -Xptxas -v` on the 12-bit `gemv_hc_down_inject_m8`. Verify: no spills, and at most 102 registers (2 CTAs of 320 per SM). Record the counts in the PR. If either fails, switch to D1's fallback (decode per token) and repeat.
- [x] 1.5 `cargo clippy --all-targets` stays at main's warning count (94), and `cargo check --features cuda` passes.

## 2. Verify: check and time the 12-bit width

- [x] 2.1 In `hc_widths`, for a packed down linear: plant stream-boundary escapes and pack both matrices by thread, as `hc_down` does, and launch both kernels through `DownWeights::bf12`, so the M = 1 reference is the 12-bit M = 1 kernel. The row text names the escapes planted. Verify: `cargo check --features cuda`; a unit test, if the clause is built in `estimate`.
- [x] 2.2 With `--bench`, time the 12-bit width variant on zeroed packed rows and tables over rotated copies sized by packed bytes (at least three times L2, as `hc_time_bf12`). Report GB/s over the packed bytes as a share of the 12-bit M = 1 kernel's escape-free GB/s, which the M = 1 row stores when it is timed. Verify: `cargo check --features cuda`.
- [x] 2.3 Record registers per thread and CTAs per SM on every HC down width row, BF16 and 12-bit, with no plan comparison (design D5). Verify: `cargo check --features cuda`; a unit test of the clause if it is a new `estimate` helper.

## 3. GB10 measurement and documentation

- [x] 3.1 Lane stop (ask the user first). On spark-5, run `tools/save-run.sh SHA-1322 widths-auto -- verify configs/qwen3.8-flash-next-nvfp4.json --bench --verify-rows 2,3,4,5,6,7,8` under the default storage. Verify: every row passes; all 14 HC down width rows say every token has the 12-bit M = 1 bits; the width-5 and width-8 estimates sum 11 classes. Record the host, CUDA version, the 12-bit HC down times at M = 2..8 and their per-token slope, and the estimates against the checkpoint run's 49.74 / 70.95 ms.
- [x] 3.2 In the same lane stop, run `tools/save-run.sh SHA-1322 widths-checkpoint -- verify configs/qwen3.8-flash-next-nvfp4.json --bench --bf16-storage checkpoint --verify-rows 2,3,4,5,6,7,8`. Verify: the BF16 width rows still pass, and their times are within the merged run's spread.
- [x] 3.3 Update `knowledge/playbooks/hyperconnection.md`: Last checked 2026-12-25; a published row for NyoomFloat12; a "Tried" row with the 12-bit width measurements; an open question on the per-token prologue, decided by the slope from 3.1. Update `knowledge/playbooks/gemv-m2-5.md` to drop "planned until SHA-1322" and add the auto rows. Verify: `cargo test --test knowledge`.
- [x] 3.4 `openspec validate add-bf12-hc-down-width --strict` passes. Verify: the command's output.

## 4. Review

- [x] 4.1 Codex cycle 3 (P2): the verify-step estimate charged the M = 1 side with the 12-bit HC down row's time with planted escapes, while the width side is escape-free. The M = 1 kernel's escape-free time is now its own timing-only row (`gemv_hc_down_inject escape-free`), the estimate's M = 1 side and the width rows' share read it, and the M = 1 row keeps its planted-escape time. Verify: `flash_next_prints_a_step_estimate_per_verify_width_with_its_u` fails on the old estimator and passes; `cargo test`; `openspec validate add-bf12-hc-down-width --strict`.
- [x] 4.2 Codex cycle 4 (P2): with the escape-free row missing, the estimate fell back to the planted-escape time. A width plan that is a 12-bit HyperConnection down kernel (`bf12` and `hc.kind == "down"`) now requires the escape-free row, and without it the width has no estimate. Verify: the step-estimate test under an `auto` plan with the row removed gives no estimate, and fails on the fallback; `cargo test`.

## Workflow follow-up

- PR "Fixes SHA-1322", codex review, merge, then `openspec archive add-bf12-hc-down-width` in its own PR.
- File the per-token prologue follow-up if 3.1's slope stays about 7.7 µs per token.
- After the merge: `tools/spark-reap.sh SHA-1322 --pr <n>`, remove the worktree, and add the headline numbers to `runs/progression.md`.
