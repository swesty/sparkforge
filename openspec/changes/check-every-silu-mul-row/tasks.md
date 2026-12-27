# Tasks

## 1. The check

- [x] 1.1 `silu_mul_worst`: every row against its own largest value, naming the worst; `silu_mul_inter`: the generated width.
- [x] 1.2 `verify` launches the manifest's grid over buffers of that many rows, and times one row.
- [x] 1.3 The one-row launch is checked as well, since it is the one timed.
- [x] 1.4 Host tests: only the last row wrong fails, a small row lost fails, the width follows the shared expert.

## 2. The other checks

- [x] 2.1 Review every check that launches a manifest grid for the same mismatch, and record the result in the PR.

## 3. On spark-5

- [x] 3.1 `verify configs/qwen3.8-flash-next-nvfp4.json` passes `silu_mul` at `--prefill-tokens` 2048 and 32768.
- [x] 3.2 A `silu_mul` that gets only the last row wrong fails the new check, and is run through the old one for comparison.
- [ ] 3.3 A `silu_mul` that writes nothing at one row fails the check.
- [ ] 3.4 `verify configs/qwen3.8-flash-next-nvfp4.json --bench` passes at the final code.

## 4. Record

- [x] 4.1 `docs/kernels.md`.
