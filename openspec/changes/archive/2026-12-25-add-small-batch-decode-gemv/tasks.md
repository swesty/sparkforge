# Tasks

GB10 runs use `tools/spark-sync.sh 979` and
`REMOTE_DIR=~/experiments/sparkforge-sha979 tools/save-run.sh 979 <label> -- verify configs/qwen3.8-flash-next-nvfp4.json --bench ...`
from sparkforge-probes. Every number that goes into the PR cites its run directory.

## 1. Plan option and baseline

- [x] 1.1 Record the M = 1 baseline: on spark-5, run `verify configs/qwen3.8-flash-next-nvfp4.json --bench` on this branch's base (`01f7f93`, after the rebase), saved as run `m1-base`; verify the run directory holds GB/s for every M = 1 GEMV, the router and the MoE layer
- [x] 1.2 Add `PlanOpts.verify_rows` (2..=8, sorted, de-duplicated) and the `--verify-rows` CLI flag (D6); verify with unit tests that an empty set produces plan JSON, generated source and cache key byte-identical to the base for every config in `configs/`, and that 1 and 9 are refused naming the value
- [x] 1.3 Plan each decode GEMV class per width: BF16, MXFP8, NVFP4 (M = 1 splits kept), HC, router, and the grouped MoE with U_max = min(M × TOPK, experts); pick rows per warp by D3 and stage activations by D4; verify with `cargo test` cases for the kernel-planning scenarios (U_max 50 at M = 5 and 80 at M = 8, `gdn_out_proj` at 98,304 B, `lm_head` at width 8 using 2 rows per warp, NVFP4 split unchanged across widths)

## 2. Decision experiment (D1)

- [x] 2.1 Add width templates for the BF16 and MXFP8 GEMVs with `acc[RPW][M]` (D2, D2a), leaving the M = 1 templates unchanged, and generate `gemv_<linear>_m<M>` for M = 2..8; verify `cargo test` covers the entry names, manifest fields and unchanged M = 1 kernel text, and `cargo check --features cuda` passes
- [x] 2.2 Add the per-width f64 check and the bitwise row check against M = 1 (including the all-rows-equal case) to `verify`; verify on spark-5 that `gemv_gdn_in_proj_m<M>` and `gemv_lm_head_m<M>` pass for M = 2..8, and that a deliberately cross-wired test kernel fails the row check
- [x] 2.3 Write the throwaway `mma.sync` swap-AB prototypes of the same two GEMVs in sparkforge-probes `SHA-979-gemv-mma/` with a README naming the command and host; commit and push them before any number is cited
- [x] 2.4 Time both versions at M = 1..8 on spark-5 (weights rotated out of L2) and apply the D1 rule per class; verify the decision table (width, CUDA-core GB/s, `mma.sync` GB/s, % of M = 1) is recorded in design.md D1 and in `knowledge/playbooks/gemv-m2-5.md`. If a class moves to `mma.sync`, stop and update this change with openspec-update-change before continuing

## 3. Dense width variants

- [x] 3.1 Extend the remaining BF16 GEMVs (PLE key and value projections) and the other MXFP8 GEMVs (GDN and QSA input and output projections) to every requested width; verify on spark-5 with `--verify-rows 4,5,8` that each passes f64 and the bitwise row check, and record GB/s against M = 1 (run `widths-d1`, widths 2..8; the GDN conv is task 3.5)
- [x] 3.2 Resolve the staging and occupancy open question for every dense variant under 95% of M = 1 at width 5 or 90% at width 8 in run `widths-d1` (every MXFP8 GEMV at M ≥ 6; `gemv_gdn_out_proj`, `gemv_qsa_o_proj` and the other shortfalls at M = 5) by measuring whole staging against K-chunked staging and reading x through L1 or L2; verify the choice and its numbers are in design.md (Open Questions moved to Decisions), with any remaining shortfall and its cause
  - Decided 2026-12-22 (D4): MXFP8 variants read x through L1/L2 where staging fits fewer than 3 CTAs per SM. Verified 2026-12-23 on spark-5 (commit `afd5e85`, run `runs/2026-12-23-SHA-979-widths-direct-r2`): all 135 kernel rows of the generated plan pass, and every width keeps the M = 1 bits.
- [x] 3.3 Extend the three HyperConnection kernels to M rows (D2); verify on spark-5 that each width passes the existing GatedResidual check per row and the bitwise row check
- [x] 3.4 Extend the dense NVFP4 GEMVs to M rows with the M = 1 splits; verify on spark-5 that the bitwise replay check and the bitwise row check pass at every requested width
- [x] 3.5 Fuse the causal conv into `gemv_gdn_in_proj_m<M>` (D7): lane 0 runs M conv steps in order and writes M state blocks; verify on spark-5 that each row's output and each state block equal M chained M = 1 launches bitwise, that a corrupted state block fails naming its row, and that the state-block layout is posted on SHA-775
- [x] 3.6 Add the 12-bit width variant of `lm_head` (D8), planned by D3; verify `cargo test` covers its entries, arguments and packed bytes under `--bf16-storage bf12`, and on spark-5 with `--bf16-storage bf12 --verify-rows 4,5,8` that each width passes f64 and the bitwise row check against the 12-bit M = 1 kernel, with GB/s and registers per thread recorded against it
- [x] 3.7 Build the D8 register fallback for the 12-bit width variants: the register table and CTAs-per-SM model in the planner, a plan note when rows per warp drop, and NVRTC registers and CTAs per SM on each width row; verify with `cargo test` that the 12-bit `lm_head` takes 2 rows per warp at widths 2..8, that BF16 keeps 4 at widths 2..4, and the CTAs-per-SM cases; and on spark-5 with `--bf16-storage bf12 --verify-rows 2,3,4,5,6,7,8` that widths 2..4 pass the bitwise row check and record GB/s against the 12-bit M = 1 kernel, with NVRTC's CTAs per SM matching the plan's (run `widths-bf12-fallback`: 99.2–102.5% of M = 1 at every width; NVRTC matched the plan at every width but 4, where its 64 registers fit 4 CTAs per SM against the plan's 3, with the same choice)

## 4. Grouped verify MoE layer (D5)

- [x] 4.1 Generate `moe_router_m<M>` writing `ids`, `w`, the ascending distinct-expert list, row masks and slots; verify on spark-5 that each row's top-k matches M = 1 bitwise, including planted ties, over sentinels
- [x] 4.2 Generate `moe_mixed_gate_up_m<M>` and `moe_mixed_down_m<M>` on the fixed U_max grid with idle groups exiting, the shared expert read once, and the per-row combine in slot order; verify on spark-5 that the U = TOPK, U = U_max and recorded-route cases (from `SHA-979-expert-overlap/expert-ids.tsv.gz`) match M = 1 bitwise per row and leave the sentinel outputs past U unchanged
- [x] 4.3 Add the MoE bench at the recorded U and at U_max, reporting U × per-expert bytes plus the shared expert; verify the run reports the measured U at M = 8 and the idle-cost gap, and resolve the fixed-grid open question in design.md (persistent CTAs only if the gap exceeds 5%)

## 5. Bench report and integration

- [x] 5.1 Report each variant's GB/s beside its M = 1 GB/s from the same session as a percentage, and print a per-step estimate per verify width with the U it assumed; verify with a `cargo test` on the report formatter and in the spark-5 run output
- [x] 5.2 Run the full verify on spark-5: `verify configs/qwen3.8-flash-next-nvfp4.json --bench --verify-rows 4,5,8`, saved as run `widths-458`, and again with `--bf16-storage bf12` as run `widths-458-bf12`; verify every variant passes, dense variants reach at least 95% of M = 1 GB/s at width 5 and 90% at width 8 (or the shortfall is recorded with its cause), and the host, CUDA version and numbers are recorded in the PR
  - Done 2026-12-21 as runs `widths-458` and `widths-458-bf12`, and again on the tree that merges main (12-bit storage by default) on 2026-12-24 at `850c42e`: `runs/2026-12-24-SHA-979-widths-merged-checkpoint` (all 135 rows pass, widths 2..8) and `-widths-merged-auto` (121 pass; the 14 12-bit HyperConnection down width variants are planned, task 5.5). Shortfalls below 95% at width 5 or 90% at width 8 and their causes: design D4 (MXFP8 at K = 6,144 and width 8, the shared expert, `ple_value_proj`) and the playbook (the HyperConnection down kernel's per-token state reads).
- [x] 5.3 Check M = 1 is unchanged (D2a): verify with `cargo test` that, for every config in `configs/`, every M = 1 kernel's text in a build with widths equals the build without, and that plan JSON, source and cache key without widths equal the base; and on spark-5 that `verify` without widths still passes for every config
- [x] 5.4 Update `knowledge/playbooks/gemv-m2-5.md` with the measured widths, U at M = 5 and 8, the D1 result, and the per-step estimates, each labelled measured with its run directory; add the headline numbers to sparkforge-probes `runs/progression.md` after merge
  - Done 2026-12-24 (playbook "Measured on the merged tree"); `runs/progression.md` after merge.
- [x] 5.5 After merging main (12-bit storage by default): list a 12-bit HyperConnection down linear's width variants as `planned` with the 12-bit kernel's arguments and a plan note, instead of dropping them (D2; the 12-bit HC down width kernel is SHA-1322); verify with `cargo test` (`a_12_bit_hyperconnection_down_width_is_listed_as_planned`, failing without the change) that under `auto` both HC down variants at width 5 are planned with the note, `hc_up` is generated, and under `checkpoint` both are generated

## Workflow follow-up

- Open the PR with `wt ready`, citing the run directories; Code Factory review.
- After merge, run `openspec archive add-small-batch-decode-gemv` and check that the three capability specs gained the new requirements.
- Reap `~/experiments/sparkforge-sha979` on spark-5 with `tools/spark-reap.sh 979 --pr <n>`.
