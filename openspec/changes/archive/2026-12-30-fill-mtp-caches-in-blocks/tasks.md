# Tasks

GB10 runs go through sparkforge-probes' `spark-sync.sh`, `save-run.sh` and `spark-gpu.sh`, in `~/experiments/sparkforge-sha1433`.
Tasks 3.2 to 3.4 stop the vLLM lane, which needs the user's go-ahead.

## 1. Only the caches

- [x] 1.1 Cut the MTP prefill's launch lists after the last cache write (D1). Verify: `the_mtp_prefill_stops_after_the_last_cache_write`.

## 2. Blocks

- [x] 2.1 Plan and generate the two GEMMs, with a note when a plan has none (D3). Verify: `tests/mtp_codegen.rs`; plans without MTP keep their source (`tests/verify_rows.rs`).
- [x] 2.2 Run blocks after a chunked prompt and count their scratch in admission (D2). Verify: host tests of the scratch layout and the admitted bytes.
- [x] 2.3 Compare blocks with groups, with a control (D4), in `verify::speculate` and in a test for the real checkpoint.

## 3. On a GB10

- [x] 3.1 On the tiny checkpoint: groups against the whole layer, and blocks against groups.
- [x] 3.2 On the real checkpoint: the same two checks, over 40 tokens and over a 4K prompt.
- [x] 3.3 `sparkforge verify configs/qwen3.8-flash-next-nvfp4.json --mtp 4 --bench` passes.
- [x] 3.4 Time to first token at 4K and 16K with and without `--mtp 4`: the MTP prefill adds at most 10%. Token-by-token output is the same with and without `--mtp`, and acceptance on the A/B prompts is unchanged within noise.

## 4. Records

- [x] 4.1 Update `README.md`, `docs/performance.md`, `docs/kernels.md`, the playbooks with the measured numbers. The capstone report is outside this repository and follows the merge.
