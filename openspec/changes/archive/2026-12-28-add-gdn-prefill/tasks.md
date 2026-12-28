# Tasks

GB10 runs go in `~/experiments/sparkforge-sha778` on spark-5, made by `spark-sync.sh`, beside the `vllm_qwen38_next` lane.
Nothing here needs the lane stopped.

## 1. Host side

- [x] 1.1 Add the `gdn_prefill` plan, its notes and its `main.rs` line. Verify: `tests/gdn_prefill.rs` checks Flash Next's
  numbers, the value-head-64 note and the missing-GEMM note.
- [x] 1.2 Add the checked host call in `src/gdn_prefill.rs`. Verify: tests refuse a zero or oversized chunk and, for each
  buffer, one that is short, null, misaligned, wrapping or overlapping, and name it.
- [x] 1.3 Drop GDN from the chunk plan's missing list and add its convolution tail and projection buffers to the arena. Verify:
  `tests/flash_next.rs`, with and without the plan.

## 2. Kernel

- [x] 2.1 Generate `gdn_prefill` from the prototype, sharing decode's gate and scaling helpers, with decode's `[channel][3]`
  convolution layout, tail and oldest-first sum. Verify: it compiles for `sm_121a` with at most 128 registers, no spills and
  the planned shared memory; Flash Next's decode kernel bodies and all other configs' plans and source stay byte-identical
  (`tests/verify_rows.rs`, `tests/bf12_storage.rs`).
- [x] 2.2 Add the extremes of design D7 and the 128-byte `static_assert`. Verify: source tests, and the crafted cases of 3.2.
- [x] 2.3 Describe the kernel, its limit and its rounding points in its header comment and `docs/kernels.md`, and give it a
  weight class in `src/gaps.rs`. Verify: `cargo test`.

## 3. GB10 checks

- [x] 3.1 `verify` against f64 at every length, against decode, and split against whole. Verify: the `gdn_prefill` row passes
  on spark-5 with three seeds, on both input distributions.
- [x] 3.2 The crafted tokens, alone and inside a block. Verify: all pass, with each error printed.
- [x] 3.3 Broken kernels fail `verify`. Verify: mutations of the convolution order, tail, state write, masks, each rounding
  point, L, M, the inverse, the norms, the gate and the decay floor all fail; results saved in sparkforge-probes. (Five BF16 roundings passed the
  largest-error limit, so `verify` gained the root mean square limit, which fails them. A sixth, of the state, passed on one
  seed of six until the orthogonal query got state values that BF16 cannot hold.)
- [x] 3.4 Time it. Verify: `cargo run --release --features cuda -- verify configs/qwen3.8-flash-next-nvfp4.json --bench
  --prefill-tokens 16384` passes in three runs of one clean commit, saved with `save-run.sh` with matching source hashes. If
  a layer takes more than 3.6 ms, find out which addition costs it before the PR. (All `gdn_prefill` rows pass in the three
  runs. Two of them exit 1 on `qsa_prefill_prep`, a check that also fails on unchanged `main` for some seeds. After the review: 3.49 to 3.58 ms on `6c99537`, with barriers that PTX defines for two groups of warps.)

## 4. Records

- [x] 4.1 Update `knowledge/playbooks/gdn-recurrence.md` (prefill section, what was tried) and `knowledge/gb10.md` (FP32 28.0
  and TF32 57.2 TFLOPS peaks, the 128-byte ring boundary). Verify: `cargo test --test knowledge --test kernel_planning_skill`.

## Workflow follow-up

- Archive the change with `openspec archive add-gdn-prefill` in the PR, then add the headline numbers to the probes
  repository's `runs/progression.md` after the merge.
