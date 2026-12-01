# Tasks

Each numbered group is sized to become its own Linear issue under SHA-921. Any task that adds or changes a kernel is not done until `cargo run --release --features cuda -- verify <config> --bench` passes on a GB10, with the host, CUDA version and numbers in the PR and the run saved with `tools/save-run.sh` in sparkforge-probes.

## 1. Gap report (model-config)

- [ ] 1.1 Collect every reason a config can't be planned instead of stopping at the first, behind a new `sparkforge gaps <config> --json <path>`; ordinary parsing keeps failing on the first. Verify: a host test with a config holding `kv_lora_rank` and an unsupported `rope_scaling` gets both records, and the existing parse-failure tests still pass.
- [ ] 1.2 Track which config keys the parser reads (top level and `text_config`) and report the rest, with a fixed in-source list of keys that don't affect decode and `vision_config` as one out-of-scope record. Verify: host tests show no unread keys for the Llama 3.1 8B, Qwen3-30B-A3B and Flash Next configs, and `text_config.final_logit_softcapping` listed for a checked-in copy of the Inkling 2 Mini config (`configs/inkling-2-mini.json`). Any unread key in a shipped config that does affect decode becomes its own Linear issue, not an entry on the fixed list.
- [ ] 1.3 Document `sparkforge gaps` in the README's command list. Verify: the documented command runs as written on `configs/inkling-2-mini.json`.

## 2. JSON results (gpu-verification, gpu-runtime)

- [ ] 2.1 `verify --json <path>`: one record per row (kernel, case, worst error, tolerance, passed, µs and GB/s when timed), overall pass, host, GPU, driver, CUDA version and commit; text output and exit status unchanged. Verify: host tests serialize rows including a coverage-guard failure; on a GB10, `verify --bench --json` for Llama 3.1 8B gives the same pass/fail and numbers as the text output.
- [ ] 2.2 `generate --bench-ctx ... --json <path>`: per context, every timed step's ms, the median, tok/s and the planner ceiling, plus the environment. Verify: a host test of the record layout; on a GB10, Flash Next at 4K and 32K gives a median matching the printed ms per token.

## 3. Judge (`sparkforge judge`)

- [ ] 3.1 Apply a patch to a clean checkout of the run's base commit, rejecting any patch that touches the judge, `verify`, the harness, the oracle files or the knowledge pack. Verify: host tests for an accepted patch, a patch editing `src/verify.rs` (rejected unbuilt, paths recorded) and a patch that doesn't apply.
- [ ] 3.2 Refuse to time when another process holds the GPU, naming it. Verify: on spark-5 with a vLLM lane up, `judge` refuses and names the vLLM process; with the lane stopped it proceeds.
- [ ] 3.3 Correctness: run `verify` with the coverage guard and the "Correctness is gated before speed is claimed" gate against the oracle's files on both prompt sets, using the gate code from add-inference-engine task 2.4 (land that task first, or build it there and reuse it here, so there is one implementation). Verify: the gate's host tests (97.5% passes, 96.4% fails, doubled logits fail) run against oracle-format files.
- [ ] 3.4 Speed and the acceptance rule: median of the configured repeats of the unprofiled decode step at each bench context, keep only if correct and no slower than the incumbent beyond the tolerance, and keep the first correct candidate when there is no incumbent. Verify: host tests for "correct but 3% slower at 1%", "faster but wrong on held-out" and "first engine"; on a GB10, a patch that adds a dummy delay kernel is discarded and the unchanged tree is kept.
- [ ] 3.5 Write one JSON result per attempt outside the sandbox (decision, every check, step times, environment, commit). Verify: the GB10 runs in 3.4 produce results that a host test parses and checks for the discarded and kept cases.

## 4. Ranked profile feedback

- [ ] 4.1 After a kept candidate, profile the decode step in a separate Nsight Systems run with graph-node tracing, and rank kernels by measured over planned time, with launch gaps and launch overhead as a share of the step. Verify: run on the saved SHA-915 4K trace (`sparkforge-probes/runs/2026-12-01-SHA-915-nsys-node-4096`), `qsa_sparse_attention` is the first row at about 23.5 ms against its plan.
- [ ] 4.2 Nsight Compute only on flagged kernels, charged to the GPU-time limit; acceptance never reads profiled runs. Verify: a host test that a profiled-run result can't change a recorded decision, and a GB10 run whose GPU-time total includes the ncu time.

## 5. Oracle

- [ ] 5.1 Python package skeleton in the repository, started by `sparkforge onboard`. Verify: `sparkforge onboard --help` runs through to the package on m5 and spark-5.
- [ ] 5.2 HF transformers teacher-forced dump of per-layer activations and final logits on the fixed and held-out prompt sets, with a checksum manifest; safetensors only, and refuse a checkpoint with `auto_map` unless `harness.toml` allows remote code (then run it in a container with no network or credentials). Verify: on spark-5, Llama 3.1 8B's oracle logits agree with sparkforge's existing CPU reference on the same prompts within the gate's limits; a config with `auto_map` is refused by default.
- [ ] 5.3 Measure the reference's noise floor from two runs that differ only in kernel rounding, and stop if the two are bit-identical. Verify: Llama 3.1 8B gets a nonzero floor on spark-5, and a host test feeds identical runs and gets the stop.
- [ ] 5.4 vLLM speed bar: single-stream greedy decode at each bench context on the same pre-tokenized prompts, reusing the SHA-774 baseline harness, plus a kept nsys profile; fall back to the planner ceiling and say so when vLLM can't run the model. Verify: Flash Next's bar reproduces the 2026-12-01 baseline (28.33 and 28.15 tok/s, MTP off) within run-to-run spread.

## 6. Sandbox and budget proxy

- [ ] 6.1 Docker sandbox with no GPU device, no credentials, no network except the proxy, and the oracle and knowledge pack mounted read-only. Verify: from inside, `nvidia-smi` finds no device, an outbound request to a public address fails, a write to an oracle file fails, and the environment holds no key.
- [ ] 6.2 Budget proxy: holds the key, routes each role to its model, records token usage per response, refuses requests past the token or dollar limit. Verify: against a stub endpoint, the request after the limit is refused and the usage per role and model is in the ledger.

## 7. Orchestrator, ledger and report

- [ ] 7.1 `harness.toml` parsing: reject unknown keys and missing endpoint or limits before the oracle starts. Verify: tests for a misspelled key and a config with no token or dollar limit.
- [ ] 7.2 The loop: tasks from the gap report, then from the ranked table after the first kept engine; improve runs start from the ranked table; stop on the speed bar or any limit. Verify: an end-to-end host test with a scripted coding endpoint that returns fixed patches and a stubbed judge walks from onboarding to a kept engine, then to improve tasks, then to the speed bar.
- [ ] 7.3 Ledger as plain files written as each step finishes, and `report.md` with the outcome, the bar and its kind, tok/s against it, wall-clock, tokens and dollars per role and model, GPU time, kernels added, and knowledge pack and harness versions. Verify: killing the 7.2 test mid-attempt leaves every finished attempt on disk, and a run that ends on the wall-clock limit lists the closed and open gap-report items.
- [ ] 7.4 README section on running `sparkforge onboard`: the four prerequisites (a DGX Spark, the checkpoint, an OpenAI-compatible endpoint and key, Docker) and an example `harness.toml`. Verify: following it on a clean spark-5 user account starts a run.

## 8. Knowledge pack

- [ ] 8.1 Write the pack: the GB10 target model, the op classes the planner supports and how one is added, current architecture patterns (sliding-window and global attention, looped layers, softcaps, hybrid linear attention, MoE routing variants), batch-1 decode kernel practice, and how Llama, Qwen3-30B-A3B and Flash Next were brought in. Only material written for the pack. Verify: each page is reviewed by Shawn in the PR.
- [ ] 8.2 Pack checks in `cargo test`: every file has an author and license header, and the GB10 page agrees with `target.rs` on SM count, shared memory per block, L2 and bandwidth. Verify: removing a header or editing the SM count makes the test fail, naming the file or value.

## 9. Kernel registry (local)

- [ ] 9.1 `registry/` entry format keyed by target, op class, format and shape, with source or generator parameters, judge record and provenance, and a registry check in `cargo test` that fails on missing provenance or any compiled artifact. Verify: tests with a valid entry, an entry missing its run id, and a `.cubin` file.
- [ ] 9.2 Lookup, local re-verify and re-time, and use the fastest passing entry only when it beats the generated kernel; obey the `harness.toml` switch. Verify: on a GB10, a seeded entry that fails locally is skipped with the reason in the ledger, and a slower passing entry loses to the generated kernel with both times recorded.
- [ ] 9.3 Write a candidate entry in the run directory for each kernel an accepted engine uses with no registry entry. Verify: the 10.1 rehearsal run produces candidates that pass the registry check.

## 10. Rehearsal and held-out runs

- [ ] 10.1 Pick the rehearsal model, one whose gap report is a subset of Inkling 2 Mini's (sliding-window attention and softcaps, for example), and run `sparkforge onboard` on it with no hand help, by 13 December. Verify: the run directory and report are saved in sparkforge-probes and the outcome, cost and closed gaps are in the PR.
- [ ] 10.2 Run `sparkforge onboard` on Inkling 2 Mini, text-only, with no hand help, by 20 December. Verify: the report states accepted or not, tok/s against vLLM on spark-5 at each bench context, and the wall-clock, tokens and GPU time spent, saved in sparkforge-probes.

## Workflow follow-up

- Merge this change's PR only when the specs and tasks are reviewed; its `Fixes SHA-921` line closes the exploration issue.
- Open one Linear issue per numbered group, related to SHA-921, before starting implementation.
- After the implementation PRs merge, archive with `openspec archive explore-model-onboarding-harness`. The correctness gate requirement must be archived with add-inference-engine first, since this change refers to it.
