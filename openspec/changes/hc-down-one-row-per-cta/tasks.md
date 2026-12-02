# Tasks

## 1. Planner

- [x] 1.1 `plan_gemv_hc` plans the down kernels as grid (N, 1, 1) with `hidden / 8` threads (`warps_per_block` = hidden / 256) when hidden is a multiple of 256 and hidden / 8 <= 1024, and `HcGemv` loses `workspace_bytes` and `counter_bytes`. Verified by `cargo test --test hc` (`flash_next_plans_two_kernels_per_mixer`: grids (324, 1, 1) and (320, 1, 1), 10 warps for down and 8 for up).
- [x] 1.2 Over-wide streams stay planned: `down_kernels_exist_at_ranks_the_up_kernel_cannot_take_and_fit_one_row_per_cta` checks hidden 8448 and 65536 (no down plan) and 8192 (down plan), and keeps the rank-321 case.
- [x] 1.3 The 8448 case also asserts that `hc_up` keeps its plan, matching the "Shapes the kernels cannot compile" scenario. Verified by `cargo test --test hc`.

## 2. Kernel and runtime

- [x] 2.1 The `HC_DOWN` template runs one CTA per row: thread t loads chunk t of every stream of the row into registers before `pdl_entry()`, then combines and normalizes, reduces the per-stream sums of squares in one barrier, and writes `y[row]`; CTA 0 writes `state_out` and `normalized`. `HC_DOWN_ARGS` drops `partial` and `count`. Verified by `cargo test --test flash_next` (grid, block 320 and 9 arguments; the PDL test's weights-only prefix check still passes for both down kernels).
- [x] 2.2 The decode binding passes no `partial`/`count`, and the arena has no `hc_partials`/`hc_counters` sizes. Verified by `cargo test` (the 525-launch binding test) and `cargo check --features cuda`.
- [x] 2.3 `verify` launches the down kernels with the new arguments in the GatedResidual check, its timing and `hc_mixer`, and keeps the four-input then NaN-sentinel bitwise replay.

## 3. GB10 verification

- [x] 3.1 `sparkforge verify configs/qwen3.8-flash-next-nvfp4.json --bench` on spark-5 passes all 32 rows: `gemv_hc_down_inject` 3.62e-3 at 29.1 µs (was 31.1), `gemv_hc_down_final` 3.60e-3 at 28.7 µs (was 31.5), both replays bitwise identical, `hc_mixer` 58.2 µs within its 61.9 µs budget. Run: sparkforge-probes `runs/2026-12-02-SHA-941-verify-one-row-down`.
- [ ] 3.2 Full model on spark-5 (stops the experimental Flash Next lane; ask first): `generate` at position 4096 with a node-level nsys trace, against the same build without this change. Report decode tok/s, `gemv_hc_down_inject`'s critical-path time per step, its in-graph GB/s, and identical greedy output tokens.

## Workflow follow-up

- After the PR merges: `openspec archive hc-down-one-row-per-cta`.
