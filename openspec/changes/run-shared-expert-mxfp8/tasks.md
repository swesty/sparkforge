# Tasks

GB10 runs go through `spark-sync.sh`, `save-run.sh` and `spark-gpu.sh` from sparkforge-probes, in
`~/experiments/sparkforge-sha1349` (and `-base` for `main`), beside the vLLM lane. Whether `load-weights` fits beside the
lane is checked first; if it does not, ask before stopping the lane.

## 1. Plan and generated source

- [x] 1.1 Put the two MXFP8 GEMM plans in the MoE-layer plan, with a note when either is missing, and size the four
  quantized-row buffers. Verify: `tests/moe_layer_prefill.rs` checks Flash Next's numbers and the missing-GEMM note.
- [x] 1.2 Stop generating `mx8_to_bf16`, `gemm_moe_shared_gate_up` and `gemm_moe_shared_down`, and drop them from
  `src/gaps.rs` and the coverage list. Verify: the manifest scenario of kernel-codegen passes, decode kernels and other
  configs' source stay byte-identical, and the updated Flash Next digests change for this reason only.

## 2. Layer call

- [ ] 2.1 Run the shared stage through `mx8_quantize` and `mx8_gemm` on the loaded bytes (design D1 to D3), and check the
  weights, kernels and scratch before the first launch. Verify: host tests refuse each short, misaligned or wrong-shape
  buffer by name; the closed-gate and NaN-accumulator GPU tests still pass.
- [x] 2.2 Bind decode's buffers in the chunk runner, remove `src/shared_bf16.rs` and the copies from the chunk's memory
  plan and `main.rs`. Verify: `tests/flash_next.rs` checks the chunk's bytes, `rg -i 'sharedbf16|mx8_to_bf16'` finds
  nothing outside archived changes, and `cargo check --features cuda` passes.

## 3. Checks

- [ ] 3.1 Stage the layer reference (design D4). Verify: `verify --moe-routes` passes on spark-5 at 4,096 and 16,384
  tokens with three seeds.
- [ ] 3.2 Broken layers fail. Verify: skipping either quantizer, swapping gate and up, reading a neighbouring block's
  scale, and skipping the gated write each fail a row; results saved in sparkforge-probes.
- [ ] 3.3 Stage the real-weight check (design D5). Verify: `load-weights --check-moe-prefill` passes on spark-5 for layers
  0 and 47, and the difference from plain decode is recorded before and after.
- [ ] 3.4 Scan the shared expert's scale bytes in the checkpoint's 48 layers, read-only. Verify: the range is recorded in
  sparkforge-probes.

## 4. Timing

- [ ] 4.1 Time the shared stage whole (design D6). Verify: `cargo run --release --features cuda -- verify
  configs/qwen3.8-flash-next-nvfp4.json --bench --moe-routes <routes> --prefill-tokens 16384` passes on spark-5.
- [ ] 4.2 Compare with `main` in one session (design D7). Verify: three alternating runs of each, saved with
  `save-run.sh`, all `gpu_shared: no`, with the 48-layer shared and total times of both in the PR.

## 5. Records

- [ ] 5.1 Update both playbooks, `docs/kernels.md`, `docs/performance.md` and `README.md` with the measured numbers.
  Verify: `cargo test --test knowledge`.
- [ ] 5.2 Update the capstone report and tracker by its `AGENTS.md`. Verify: the report builds and its page shows the new
  numbers.

## Workflow follow-up

- Archive the change with `openspec archive run-shared-expert-mxfp8` in the PR, then add the headline numbers to the
  probes repository's `runs/progression.md` after the merge.
