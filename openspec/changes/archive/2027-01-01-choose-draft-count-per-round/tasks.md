# Tasks

## 1. Drafter and planning

- [x] 1.1 Write each draft's confidence from the selector kernel, with an f64 reference and a planted fault that counts the draft in the sum; verify with `cargo test` and `verify --drafter` on spark-5
- [x] 1.2 Plan the four verify widths over one set of per-row buffers sized for 8 rows, and generate an accept kernel per count with one ring stride; verify with unit tests that every shared buffer has one address for all four counts and that a fixed count's plan, sources and launches are unchanged

## 2. Rounds with a read after each

- [x] 2.1 Capture the first draft and one graph per count that ends with the next round's drafts, and run them with the counts taken from a given list, reading each round's result; verify with `cargo check --features cuda --tests` and unit tests of the host loop on made-up rounds
- [x] 2.2 Check changing counts on the small checkpoint: every ordered pair after no, some and all drafts accepted, rows past the width filled, plus a planted stale read that must fail; verify on spark-5 with `cargo test --release --features cuda --test block_round -- --ignored`
- [x] 2.3 Make the recording run's three fixes (compare tokens, name the head, mark the draft's score), each with a test that fails without it; verify with `cargo test --test drafter --test speculation --test block_round`

## 3. First measurement, in the one approved lane stop (about 30 minutes)

- [x] 3.1 Write the series into sparkforge-probes `SHA-1545-draft-scores/` with the checks before the stop, a time limit, and a comparison of the lane's command before and after; verify with `CHECK_ONLY=1`, and push it before the run
- [x] 3.2 Time 7 drafts in batches against 7 with the read, alternating, then 2, 4, 6 and 7 with the read, on the 8 short prompts in one load, with startup time beside today's; record the 14 prompts again with the hidden-state check as time allows; verify that every output is plain decode's and the log says `gpu_shared: no` and `cpu_shared: no`
  - **Accepted gap (owner, 2027-01-01):** both loads over the 8 short prompts say `cpu_shared: yes`, for 1 of 126 and 1 of 145 readings, so the short prompts' round times are not cited. The same
    counts timed on the 6 long prompts are `no`/`no`, and every output is plain decode's in all of them.
- [x] 3.3 Decide: go on if the read adds at most 2 ms a round. Otherwise stop, post the result on the issue and ask the user; verify that the issue has the number and the decision

## 4. The rule

- [x] 4.1 Add the rule with task 3.2's round times; verify with unit tests of the spec's scenarios, and that on the recorded scores it picks the same counts as `replay.py`'s rule with the same numbers
- [x] 4.2 Add `--drafts auto`, the new default, the refusals and the report; verify with `cargo test --test speculation` and the option tests

## 5. Verification on a GB10

- [x] 5.1 Run `cargo run --release --features cuda -- verify configs/qwen3.8-flash-next-nvfp4.json --verify-rows 3,5,7,8 --bench` and the same with `--drafter configs/qwen3.8-flash-next-dflash2.json --bench` on spark-5 (one run takes only one of the two options); verify that every row passes, and record host, CUDA version and numbers in the PR
- [x] 5.2 Ask the user for the final lane stop. Then run `auto` against a fixed 5, alternating, on the 8 short prompts, the 6 long ones, and the same seed twice at temperature 0.8; verify that greedy output equals plain decode's with `--token-by-token` on all 8 and that the seeded runs match
- [x] 5.3 Decide the default: `auto` if its 8-prompt mean beats a fixed 5 by more than 2% in unshared runs. Otherwise change the spec, the option's default and its help text back to 5; verify that spec, help text and behaviour agree
  - **Decided (owner, 2027-01-01): `auto`, on 6 of the 8 prompts.** Its mean over the 6 with an unshared pair of runs is 7.8% above a fixed 5. The two chat prompts have no unshared pair, so the 8-prompt
    mean this task asks for does not exist. With them left out of the evidence, a fixed 5 would have to be 32% faster than it read on both for the gain over all 8 to fall to 2%.

## 6. Documentation

- [x] 6.1 Update `README.md`, `docs/performance.md`, `docs/kernels.md` and `knowledge/playbooks/dflash2-drafter.md` with the results and their runs; verify with `cargo test --test knowledge`

## Workflow follow-up

- Open the PR, handle its review, archive this change with `openspec archive choose-draft-count-per-round`, and update the capstone report and page after the merge.
