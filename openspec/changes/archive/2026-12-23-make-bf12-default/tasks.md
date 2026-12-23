# Tasks

## 1. Planner: `auto` storage

- [x] 1.1 Add `Bf16Storage::Auto` (`src/plan.rs`), keeping `Checkpoint` as the `#[default]` and `plan::build` on `Checkpoint`; format every `BF16 storage ...` plan note with the storage's name. Verify: `cargo test --test bf12_storage` still passes unchanged.
- [x] 1.2 Under `Auto`, turn each `packs_head` / `packs_down` refusal into a kept linear with a plan note naming it and the reason (no `--bf16-storage checkpoint` advice), and add no note for a model with no hybrid mixer (design Decisions 1-2). Verify with new tests in `tests/bf12_storage.rs`: head K 256 kept with a note naming `lm_head` and K; a 2-stream mixer's down linears kept with the stream count; a 4-stream mixer of hidden 128 kept with the hidden size; Flash Next under `auto` equals `bf12` (ops, bytes, decode budget) apart from the note text; a dense config under `auto` equals its `checkpoint` plan with no storage note; each `auto` case still fails under `bf12`.
- [x] 1.3 Load plan under `auto`: verify with a test in `tests/load_plan.rs` that a hybrid checkpoint whose head is kept loads `lm_head.weight` as stored (no row or escape table) while its packed down matrices get three buffers, and that Flash Next's decode program binds the same weights under `auto` as under `bf12` (`assemble` is a function of the checkpoint's load plan and those bindings, so the buffers and bytes are the same; no header-only Flash Next checkpoint exists off spark-5, where 3.2 and 3.3 load the real one).

## 2. CLI default

- [x] 2.1 Add `auto` to the `Storage` value enum and make it the default of `--bf16-storage` on `plan`, `emit`, `load`, `verify` and `generate`; on `generate` take `Option<Storage>` resolved to `auto`, and let `--serve-steps` reject only an explicit `bf12` or `auto` (no option and an explicit `checkpoint` still run it). Update the option's help text. Verify: a CLI test runs `plan configs/qwen3.8-flash-next-nvfp4.json` with no option and finds the three packed linears and the 12-bit byte budget, and with `--bf16-storage checkpoint` finds the 7.34 GB budget; `cargo check --features cuda` passes.
- [x] 2.2 Update README (`--bf16-storage` paragraph: values, default `auto`, what `auto` keeps; the plan example lines), `docs/performance.md` and the "off by default" rows in `knowledge/playbooks/gemv-m1.md` and `knowledge/playbooks/hyperconnection.md`. Verify: `cargo test --test knowledge` passes and `grep -rn "off by default" README.md docs knowledge` no longer describes 12-bit storage.

## 3. GB10 checks (spark-5)

- [x] 3.1 `cargo test --release --features cuda` on spark-5 at the branch head, including the tiny hybrid `generate` test with no storage option (its head is kept under `auto`). Verify: all pass; record host, CUDA version and commit in the PR.
- [x] 3.2 `verify configs/qwen3.8-flash-next-nvfp4.json --bench` with no storage option (lane up, idle) via `tools/save-run.sh`. Verify: every row passes and the 12-bit `gemv_lm_head` and down kernel rows are present and bitwise equal to their BF16 kernels; run directory cited in the PR.
- [x] 3.3 Paired 4K step series (needs a go-ahead to stop the spark-5 lane): six randomized pairs of `generate` at a 4,096-token prompt, 256 steps, one build, no option against `--bf16-storage checkpoint`, judged with `paired.py`; report the load's open, copy and read-back seconds for both. Verify: verdict and per-pair ms recorded in the PR and `runs/progression.md`, the same output ids in every run, and the default step below 32 ms.

## Workflow follow-up

- Open the PR with `wt ready` ("Part of SHA-916"); after it merges, `openspec archive make-bf12-default` in its own PR.
- Close SHA-916 if 3.3 confirms the default step below 32 ms.
- Reap `~/experiments/sparkforge-sha916` on spark-5 with `tools/spark-reap.sh SHA-916 --pr <n>` once SHA-916 is Done.
