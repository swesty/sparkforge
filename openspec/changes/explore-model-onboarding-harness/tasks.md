# Tasks

Each numbered group is sized to become its own Linear issue under SHA-921. Any task that adds or changes a kernel is not done until `cargo run --release --features cuda -- verify <config> --bench` passes on a GB10, with the host, CUDA version and numbers in the PR and the run saved with `tools/save-run.sh` in sparkforge-probes.

## 1. Gap report (model-config)

- [ ] 1.1 Collect every reason a config can't be planned instead of stopping at the first, behind a new `sparkforge gaps <config> --json <path>`; ordinary parsing keeps failing on the first. Verify: a host test with a config holding `kv_lora_rank` and an unsupported `rope_scaling` gets both records, and the existing parse-failure tests still pass.
- [ ] 1.2 Track which config keys the parser reads (top level and `text_config`) and report the rest, with a fixed in-source list of keys that don't affect decode and `vision_config` as one out-of-scope record. Verify: host tests show no unread keys for the Llama 3.1 8B, Qwen3-30B-A3B and Flash Next configs, and `text_config.final_logit_softcapping` listed for a checked-in copy of the Inkling 2 Mini config (`configs/inkling-2-mini.json`). Any unread key in a shipped config that does affect decode becomes its own Linear issue, not an entry on the fixed list.
- [ ] 1.3 Document `sparkforge gaps` in the README's command list. Verify: the documented command runs as written on `configs/inkling-2-mini.json`.

## 2. JSON results (gpu-verification, gpu-runtime)

- [ ] 2.1 `verify --json <path>`: one record per row (kernel, case, worst error, tolerance, passed, µs and GB/s when timed), overall pass, host, GPU, driver, CUDA version and commit; text output and exit status unchanged. Verify: host tests serialize rows including a coverage-guard failure; on a GB10, `verify --bench --json` for Llama 3.1 8B gives the same pass/fail and numbers as the text output.
- [ ] 2.2 `generate --bench-ctx ... --json <path>`: per context, every timed step's ms, the median, tok/s and the planner ceiling, plus the environment. Verify: a host test of the record layout; on a GB10, Flash Next at 4K and 32K gives a median matching the printed ms per token.
- [ ] 2.3 `generate --serve-steps`: prefill, one forced-token decode step per request (top-1 and the forced token's logprob), per-layer activations on request, and no step started before its request arrives. Verify: a host test of the request and answer format; on a GB10, Llama 3.1 8B fed its own top-1 tokens reproduces `generate`'s greedy output for 32 steps, and an nsys trace with a 100 ms pause between requests shows no decode launch inside the pause.

## 3. Judge (`sparkforge judge`)

- [ ] 3.1 The judge's run-local git repository (base commit plus one commit per kept patch) and patch application to a clean checkout of the current incumbent, rejecting any patch whose cumulative diff from the base touches the judge, `verify`, the step protocol, the harness, the oracle files or the knowledge pack, and recording a patch that no longer applies after another keep as stale. Verify: host tests for an accepted patch, a patch editing `src/verify.rs` (rejected unbuilt, paths recorded), a patch that doesn't apply, a stale patch whose task returns to the list, and a second patch that edits a kernel file the first kept patch added and keeps the first patch's loader changes.
- [ ] 3.2 Refuse to time when any process other than the candidate container holds the GPU, naming it, and never stop or start that process. Verify: on spark-5 with a vLLM lane up, `judge` refuses, names the vLLM process and the lane is still serving afterwards; with the lane stopped by hand it proceeds.
- [ ] 3.3 Correctness: run `verify` with the coverage guard in the candidate container (a failure discards, a pass alone keeps nothing), then drive the candidate over `generate --serve-steps` and compute the "Correctness is gated before speed is claimed" gate on the host from its replies, against the oracle on both prompt sets and on the timed steps, using the gate code from add-inference-engine task 2.4 (land that task first, or build it there and reuse it here, so there is one implementation). Verify: the gate's host tests (97.5% passes, 96.4% fails, doubled logits fail) run against oracle-format files, and a host test with a stub candidate that is correct on the correctness pass but wrong on timed steps is discarded.
- [ ] 3.4 Speed and the acceptance rule: the judge's own timestamps on `--serve-steps` replies, median of the configured repeats at each bench context, incumbent and candidate alternating in the same session, relative speed tracked as the product of incumbent-relative ratios, keep only if correct and within the tolerance of the best relative speed at every context, and keep the first correct candidate when there is no incumbent; measure the pipe round trip with a null responder. Verify: host tests for "correct but 3% slower at 1%", "10.00, 10.09, 10.18 ms at 1% keeps the second and discards the third", "faster but wrong on held-out", "first engine" and a stub candidate that prints a false fast time; on a GB10, a patch that adds a dummy delay kernel is discarded and the unchanged tree is kept.
- [ ] 3.5 Write one JSON result per attempt in a judge-owned directory (decision, every check, judge-measured step times for candidate and incumbent, environment, commit), with only aggregate held-out metrics in the copy agents get. Verify: the GB10 runs in 3.4 produce results that a host test parses and checks for the discarded and kept cases, and a host test confirms the agents' copy carries no per-token held-out data.

## 4. Ranked profile feedback

- [ ] 4.1 After a kept candidate, profile the decode step in a separate Nsight Systems run with graph-node tracing inside a candidate container, and rank kernels by measured over planned time, with launch gaps and launch overhead as a share of the step. Verify: run on the saved SHA-915 4K trace (`sparkforge-probes/runs/2026-12-01-SHA-915-nsys-node-4096`), `qsa_sparse_attention` is the first row at about 23.5 ms against its plan.
- [ ] 4.2 Nsight Compute only on flagged kernels, inside the candidate container (with whatever profiling permission ncu needs there, and no more), charged to the GPU-time limit; acceptance never reads profiled runs. Verify: a host test that a profiled-run result can't change a recorded decision, and a GB10 run whose GPU-time total includes the ncu time.

## 5. Oracle

- [ ] 5.1 Python package skeleton in the repository, started by `sparkforge onboard`. Verify: `sparkforge onboard --help` runs through to the package on m5 and spark-5.
- [ ] 5.2 HF transformers teacher-forced dump of per-layer activations and final logits on the fixed and held-out prompt sets, plus a held-out sequence per bench context with the reference top-1 and logprob at each timed position, with a checksum manifest; the held-out prompts and references go in a judge-only directory; safetensors only, and refuse a checkpoint with `auto_map` unless `harness.toml` allows remote code (then run it in a container with no network or credentials). Verify: on spark-5, Llama 3.1 8B's oracle logits agree with sparkforge's existing CPU reference on the same prompts within the gate's limits; a config with `auto_map` is refused by default.
- [ ] 5.3 Measure the reference's noise floor from two runs that differ only in kernel rounding, and stop if the two are bit-identical. Verify: Llama 3.1 8B gets a nonzero floor on spark-5, and a host test feeds identical runs and gets the stop.
- [ ] 5.4 vLLM speed bar: single-stream greedy decode at each bench context on the same pre-tokenized prompts, reusing the SHA-774 baseline harness, plus a kept nsys profile; when vLLM can't run the model and `harness.toml` sets no bar, record that the run has no comparable bar (the planner ceiling is reported for information, never used as the bar). Verify: Flash Next's bar reproduces the 2026-12-01 baseline (28.33 and 28.15 tok/s, MTP off) within run-to-run spread, and a host test with vLLM stubbed to fail gets "no comparable bar" and a run that exits zero once an engine is accepted.

## 6. Sandbox and budget proxy

- [ ] 6.1 Docker agent sandbox with no GPU device, no credentials, no network except the proxy, and only the fixed-set oracle files and the knowledge pack mounted read-only. Verify: from inside, `nvidia-smi` finds no device, an outbound request to a public address fails, a write to a fixed-set oracle file fails, no held-out file can be found anywhere, and the environment holds no key.
- [ ] 6.2 Budget proxy: holds the key, routes each role to its model, reserves each request's `max_tokens` against the remaining token or dollar budget before forwarding (lowering it to fit, refusing when nothing remains) and settles against the reported usage, and records usage per response. Verify: against a stub endpoint, the request after the limit is refused, two concurrent requests near the limit can't both spend the remainder, a dollar-limited stub stops at the limit computed from the configured prices, and the usage per role and model is in the ledger.
- [ ] 6.3 Candidate container: one per attempt, removed after it, with the GPU through the NVIDIA Container Toolkit, no network, no credentials, all capabilities dropped, no privilege escalation, a read-only root filesystem, the checkpoint and vendored crates read-only, and only the candidate tree and an output directory writable; the judge builds (`cargo build --offline`), verifies, drives and profiles candidates and registry entries only here. Verify: on spark-5, a test candidate runs a GPU kernel while opening a judge-owned test file and an outbound connection both fail, and a test patch whose `build.rs` tries to write the judge's results directory fails without changing any result.

## 7. Orchestrator, ledger and report

- [ ] 7.1 `harness.toml` parsing: reject unknown keys, a missing endpoint or limits, and a dollar limit with any configured model lacking an input or output price, before the oracle starts. Verify: tests for a misspelled key, a config with no token or dollar limit, and a dollar-only config whose implementer model has no output price.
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
