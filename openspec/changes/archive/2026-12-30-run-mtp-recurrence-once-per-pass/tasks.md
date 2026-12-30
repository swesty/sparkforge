# Tasks

## 1. Engine

- [x] 1.1 Give each GDN layer one state and one log in the arena, and add the count buffer (D1, D2); `cargo test` covers the sizes in `tests/verify_program.rs` and `tests/flash_next.rs`
- [x] 1.2 Bind one `gdn_recurrence_m<M>` per GDN layer in the verify pass and drop the per-row launches; the launch list and argument tests in `tests/verify_program.rs` pass at K = 1 to 4
- [x] 1.3 Copy the count in place of the GDN states in the select table, and write the count buffer with the round's tables; the select table test passes
- [x] 1.4 Add `bind_state_fold` (D3); a test checks that it launches `gdn_state_fold` once per GDN layer with that layer's state and log
- [x] 1.5 Correct the memory line that `generate --mtp` prints and the module comments that describe slots; no comment in `src` still says the GDN state has slots (`grep -rn "state slot" src`)

## 2. Checks on real weights

- [x] 2.1 Compare the states and histories after select and fold, and add the second pass and its control (D4); `cargo check --features cuda` passes
- [x] 2.2 On a GB10, run the round checks (verify pass, round graph, MTP prefill, speculative run) on a tiny checkpoint; then, in the lane stop of 3.2, on Flash Next's weights; all pass
- [x] 2.3 Break the wiring on purpose (count left at 0, one layer's log bound to another's) and confirm the check fails each time on the tiny checkpoint

## 3. Kernels and timing on a GB10

- [x] 3.1 Run `verify configs/qwen3.8-flash-next-nvfp4.json --mtp 4 --verify-rows 2,3,4,5,6,7,8 --bench` on spark-5 and save the run; 0 failing rows
- [x] 3.2 With the user's go-ahead to stop the lane, trace a round on `main` and on this branch, two traces a side; the branch's trace has 36 `gdn_recurrence_m5` and no `gdn_recurrence`
- [x] 3.3 In the same stop, run `generate --mtp 4 --token-by-token` on the eight fleet prompts, alternating `main` and this branch; the output ids equal `main`'s and plain decode's on every prompt, and every timing cited comes from a run with `gpu_shared: no` and `cpu_shared: no` (5 of the 16 read `cpu_shared: yes`, from readings at least 86 s before the end of the run; the docs say so and give the four clean pairs, which show the same saving)

## 4. Docs

- [x] 4.1 Update `README.md`, `docs/performance.md`, `docs/kernels.md` and `knowledge/playbooks/gdn-recurrence.md` with the measured numbers and their runs; `cargo test --test knowledge` passes

## Workflow follow-up

- Archive the change with `openspec archive run-mtp-recurrence-once-per-pass` in the same pull request.
- Add the headline numbers to `runs/progression.md` in sparkforge-probes after the merge.
- Update the capstone report's figures, tracker and web page as its `AGENTS.md` says, once `main` has this change (was task 4.2; the report describes `main`).
