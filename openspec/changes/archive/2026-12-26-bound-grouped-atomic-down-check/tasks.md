# Tasks

## 1. Is the failure rounding?

- [x] 1.1 Record the seed 6 value with its bound, the share it uses, and whether the adds can produce it.

## 2. The check

- [x] 2.1 `atomic_worst`: the worst share of the bound over a chunk, and its token; both atomic checks use it.
- [x] 2.2 Host tests: the seed 6 value passes, a lost add fails and names its token, an unwritten row fails.

## 3. On spark-5

- [x] 3.1 `verify` with seeds 1 to 8 passes at `--prefill-tokens` 2048 and 8192.
- [x] 3.2 A `down` that skips one row's add fails the new check, and is run through the old one for comparison.
- [x] 3.3 `verify configs/qwen3.8-flash-next-nvfp4.json --bench --moe-routes <routes>` passes at the final code.

## 4. Record

- [x] 4.1 `docs/kernels.md` and the prefill playbook.
