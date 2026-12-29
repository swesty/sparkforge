# Tasks

GB10 runs go through `spark-sync.sh`, `save-run.sh` and `spark-gpu.sh` from sparkforge-probes, in
`~/experiments/sparkforge-sha1429` (and `-base` for `main`), beside the vLLM lane. Whether `load-weights` fits beside the
lane is checked first; if it does not, ask before stopping the lane.

## 1. Plan and generated source

- [x] 1.1 Give `GEMM_MX8` its epilogue parameter and generate `quant_mx8_rows_gate`, `gemm_shared_act` and
  `gemm_shared_down_gated` for a MoE-layer prefill plan (design D1 to D3). Verify: host tests show the six plain GEMMs'
  source byte-identical to `main`'s, the manifest scenario of kernel-codegen passes, other configs' source is unchanged, and Flash
  Next's digests change for this reason only.
- [x] 1.2 Replace the three BF16 scratch buffers with the gate's in the plan, and refuse a shared width that is not a
  multiple of 64. Verify: `tests/moe_layer_prefill.rs` checks Flash Next's bytes and the note for a width of 672.

## 2. Layer call

- [x] 2.1 Launch the three folded kernels in `shared`, with their buffers and grids in the checks that run before the first
  launch (design D5, D6). Verify: host tests refuse a short or misaligned gate buffer and another plan's kernels by name; the
  closed-gate and NaN-accumulator GPU tests still pass.
- [x] 2.2 Move the six separate steps into a function that only the checks call, on buffers of its own. Verify: `rg` finds no
  caller outside `verify`, `load-weights --check-moe-prefill` and tests.

## 3. Checks

- [x] 3.1 Check the steps against f64 and the folded call against the steps, byte for byte, in both modes (design D4).
  Verify: `verify --moe-routes` passes on spark-5 for plans of 4,096 and 16,384 tokens with three seeds.
- [x] 3.2 Add a GPU test for ragged token counts and the extreme rows. Verify: it passes on spark-5 at 1, 1,816, 4,096 and 4,097
  tokens.
- [x] 3.3 Broken folds fail. Verify: gate and up swapped, one gate off by 2^-7, a neighbouring block's scale, a skipped
  activation write and a skipped gated write each fail a row; results saved in sparkforge-probes.
- [x] 3.4 Run the real-weight check with the byte comparison. Verify: `load-weights --check-moe-prefill` passes on spark-5 for
  layers 0 and 47.

## 4. Timing

- [x] 4.1 Give the three folded kernels bench rows, and time the shared stage whole. Verify: `cargo run --release --features cuda --
  verify configs/qwen3.8-flash-next-nvfp4.json --bench --moe-routes <routes> --prefill-tokens 16384` passes on spark-5.
- [x] 4.2 Compare with `main` in one session (design D7). Verify: three alternating runs of each, saved with `save-run.sh`,
  all `gpu_shared: no` and `cpu_shared: no`, with both 48-layer shared times and the gain as a share of 77 ms in the PR.

## 5. Records

- [x] 5.1 Update both playbooks (results, the closed open question, the two published ideas found), `docs/kernels.md`,
  `docs/performance.md` and `README.md`. Verify: `cargo test --test knowledge`.

## Workflow follow-up

- Archive the change with `openspec archive fold-shared-expert-steps` in the PR, then add the headline numbers to the probes
  repository's `runs/progression.md` after the merge.
- After the merge, update the capstone report, tracker and page by its `AGENTS.md`: they describe `main`.
