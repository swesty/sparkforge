# Tasks

GB10 runs go through `spark-sync.sh`, `save-run.sh` and `spark-gpu.sh` from sparkforge-probes, in `~/experiments/sparkforge-sha1432`
(and `-base` for `main`), beside the vLLM lane. Any run that needs the lane stopped is asked for first.

## 1. Choose the shapes

- [x] 1.1 Read the queued spark-5 run of the prototypes and fix D3's threshold and D7's widths. Verify: its `env.txt` says `gpu_shared: no`
  and `cpu_shared: no`, all variants kept have the same bits, and the results and both Nsight Compute reports are in sparkforge-probes.

## 2. MXFP8 rows and the MoE layer

- [x] 2.1 Add the f32-first row helper and use it in every MXFP8 `_m<M>` projection (D2), with the plan's
  block shape for long rows (D3). Verify: host tests pin the rule at Flash Next's shapes, one-token sources are byte-identical to `main`'s, and `verify
  --verify-rows 2,3,4,5,6,7,8` passes on spark-5.
- [x] 2.2 Rework `moe_mixed_gate_up_m<M>` and `moe_mixed_down_m<M>` (D1). Verify: the bitwise layer check passes on spark-5 for its
  three routings at every width.
- [x] 2.3 Check the f64 fallback. Verify: a GPU test runs rows that need it beside rows that do not, at widths 2, 5 and 8, against the
  one-token kernel; a helper that ignores the vote fails it.

## 3. Router and HyperConnection

- [x] 3.1 Rank each row on its own warp (D5). Verify: the router check passes on spark-5 at every width, and a GPU test covers all-equal,
  repeated, NaN and infinite rows.
- [x] 3.2 Sum tokens together in `gemv_hc_up_m<M>` and the down width kernels (D6). Verify: their bitwise checks pass on spark-5 at every width.
- [x] 3.3 Time the routers on random weights. Verify: `verify --bench` on spark-5 reports the width routers near the prototype's times, and the
  old zero-weight times are named in the playbook as wrong.

## 4. Recurrence

- [x] 4.1 Plan and generate `gdn_recurrence_m<M>` and `gdn_state_fold` (D4). Verify: host tests check both manifest entries, the log bytes and
  that a plan without verify widths is unchanged.
- [x] 4.2 Check them against chained one-token launches. Verify: `verify` passes on spark-5 at every width for every accepted count, on the crafted
  states of the one-token check too; a kernel that drops a log entry or folds one too many fails.
- [x] 4.3 Time them and add them to the verify-step estimate. Verify: `verify --bench` prints a row per width and the estimate counts the class.

## 5. Results

- [x] 5.1 Compare with `main` in one session. Verify: `cargo run --release --features cuda -- verify configs/qwen3.8-flash-next-nvfp4.json --bench
  --verify-rows 2,3,4,5,6,7,8` alternates three times between the two builds on spark-5, saved with `save-run.sh`, all with `gpu_shared: no` and
  `cpu_shared: no`; no kernel is slower at widths 2 to 5, and each acceptance number of the issue is met or its measured reason recorded.
  Accepted by the user on 2026-12-30: five kernels are 0.3 to 2.7 µs slower alone (`gemv_gdn_out_proj` and `gemv_qsa_o_proj` at 3 tokens,
  `moe_router` and `gemv_shared_down` at 2, `gemv_shared_gate_up` at 4).
- [x] 5.2 Break down a 5-token check inside a real speculative round, before and after, on a scratch merge with the speculative-decoding
  branch. Verify: both nsys reports are in sparkforge-probes and the PR has the table per kernel.
  Done on `main` and this change instead of a scratch merge, because speculative decoding has merged since.
- [x] 5.3 Rerun the draft-count estimate with the new times. Verify: `category_model.py` and `verify_gap.py` outputs are saved and quoted in the PR.
- [x] 5.4 Update the four playbooks, `docs/kernels.md`, `docs/performance.md` and `README.md`. Verify: `cargo test --test knowledge`.

## Workflow follow-up

- Archive the change with `openspec archive speed-up-wide-verify-kernels` in the PR, then add the headline numbers to the probes repository's
  `runs/progression.md` after the merge.
- After the merge, update the capstone report, tracker and page by its `AGENTS.md`.
- Offer the speculative-decoding thread the engine change D4 describes.
