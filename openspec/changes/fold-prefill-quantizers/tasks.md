# Tasks

GB10 runs go through `spark-sync.sh`, `save-run.sh` and `spark-gpu.sh` from sparkforge-probes, in
`~/experiments/sparkforge-sha1457` (and `-base` for `main`). Shawn's yes to spark-5 for this ticket comes first, and a separate
yes before the vLLM lane is stopped.

## 1. Generated source and plan

- [x] 1.1 Generate the MXFP8 forms of `gdn_prefill`, `hc_prefill_up` and `qsa_prefill_attention` from the BF16 forms'
  templates (design D1). Verify: `tests/prefill_folds.rs` shows the BF16 forms' source unchanged and each new form different in its
  last step only.
- [x] 1.2 Replace `quant_mx8_rows_gate` with `quant_mx8_fp4_rows_gate`. Verify: the MoE layer's host tests pass.
- [x] 1.3 Plan the mixer's form only where an MXFP8 GEMM reads it, and size the chunk's values without the BF16 copies.
  Verify: `tests/hc_prefill.rs` and `tests/flash_next.rs` cover both cases and the sizes; other configs' digests do not change.

## 2. Launches

- [x] 2.1 Give each stage's output a format, and check it before the launch (design D2). Verify: host tests refuse a short or
  misaligned MXFP8 output by name.
- [x] 2.2 Run the new forms in the prompt chunk and the merged quantizer in the MoE layer call. Verify:
  `tests/prefill_chunk.rs` shows each projection reading exactly the rows the stage before it wrote.

## 3. Checks on spark-5

- [ ] 3.1 `verify` passes for plans of 4,096 and 16,384 tokens, with `--moe-routes`.
- [ ] 3.2 The GPU tests pass, among them each chunk layer against decode's kernels.
- [x] 3.3 Broken folds fail: a neighbouring block's scale, a skipped scale write, a token past the chunk stored, and the
  wrong expert's `input_scale` each fail a row. Results saved in sparkforge-probes.
- [x] 3.4 The loaded kernels' registers and local memory are recorded, and the mixer's form keeps two blocks per SM.

## 4. Timing on spark-5

- [ ] 4.1 `sparkforge verify configs/qwen3.8-flash-next-nvfp4.json --bench --moe-routes <routes> --prefill-tokens 16384` passes, with a
  bench row for each new kernel.
- [x] 4.2 Time to first token for a 16,384-token prompt, `main` and this change alternating in one session with
  `gpu_shared: no` and `cpu_shared: no`.
- [x] 4.3 cuDNN and sparkforge timed on `out` (2,560 × 6,144) at 16,384 tokens in one session.

## 5. Records

- [x] 5.1 Update the `prefill-gemm` playbook with each result, also the ones that did not pay, and `docs/kernels.md`,
  `docs/performance.md` and `README.md`. Verify: `cargo test --test knowledge`.

## Workflow follow-up

- Archive the change with `openspec archive fold-prefill-quantizers` in the PR, then add the headline numbers to the probes
  repository's `runs/progression.md` after the merge.
- After the merge, update the capstone report, tracker and page by its `AGENTS.md`: they describe `main`.
