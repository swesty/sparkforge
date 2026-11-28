# Proposal

## Why

Qwen3.8 Flash Next mixes its 4-stream residual with a HyperConnection (HC) mixer before every attention block, before every MoE block, and once at the end: 97 mixers per decode token.

- **Bytes:** each mixer reads 13.2 MB of BF16 weights, so the mixers read 1,283 MB per token (17% of the 7,338 MB a decode token reads).
- **Time:** on the fleet engine the HC chain is 19% of batch-1 decode GPU time, and a naive engine spends 4–5 launches per mixer.
- **The gap:** sparkforge has no HC kernel. All five HC op classes are `planned`.

## What Changes

- **Two fused kernels per mixer** (fusions F1 and F2 of the engine plan), following the fork's `GatedResidual` math (vLLM `qwen4_exp/nvidia/ops/hc.py`) and its BF16 rounding points.
  - **`gemv_hc_down_inject` / `gemv_hc_down_final`:** optional combine `bf16(state[s] + 2 sigmoid(inj[s]/4) block_output)`, the grouped Gemma RMSNorm of each 2560-wide stream with its F32 weights, and the merged down GEMV (320 low-rank rows plus 4 injection rows; 320 for the final mixer), BF16 out.
    - The grid is (row blocks of 8 warps, 4 streams). Each CTA recomputes only its own stream's combine and norm, from L2, and dots that stream's 2560-wide slice of its rows.
    - The 4 stream partials merge in fixed order in the last CTA to arrive, with self-resetting counters, so the output is bitwise reproducible.
    - The injection rows come from `block_inject_weight` through their own pointer, so the loader doesn't stack the two tensors.
    - Row block 0 writes the combined state and the normalized streams.
  - **`gemv_hc_up`:** scaled SiLU `bf16((d/4) sigmoid(d/4))` of the 320 down outputs, the up GEMV over the 4 rows of each output, sigmoid, and the gated mean `bf16(sum_s sigmoid(logit) normalized / 4)`. One warp per output; the gate logits never leave registers.
- **The ticket's unknown constant:** the scaled-SiLU divisor is `hc_count` (4).
- **Planner.** The three HC linears get an HC plan (grid, workspace and counters). The `hc_combine_norm` and `hc_final_norm` op classes fold into the down kernels' op classes with the same bytes. Flash Next goes from 28 to 26 op classes with identical decode bytes.
- **Codegen.** Hybrid plans generate the three HC kernels. Every valid hybrid now has generated kernels, because the planner refuses quantized HC weights.
- **Verification.** `sparkforge verify` checks each HC kernel against an f64 reference of `GatedResidual` with the same BF16 rounding points.
  - The down kernel is checked with and without a pending combine, on four inputs over the same counters, plus a bitwise replay over a NaN sentinel.
  - With `--bench` it times each kernel, and a whole mixer (down then up, back to back) against the budget of 1.15 x 13.2 MB / 245 GB/s.

**Expected GB10 effect.** The ticket's bar is at most 62 µs per mixer. A standalone prototype on spark-5 measured 60.1–62.4 µs for down then up back to back, with down at about 200 GB/s and up at 233–244 GB/s.
- **Why down is slower:** a 6.6 MB kernel pays about 4–5 µs of pipeline fill and drain at its boundaries; skipping the combine and norm saved only about 1 µs.
- **At 61 µs per mixer:** the 97 mixers cost 5.9 ms of a token.

All of this is measured with `cargo run --release --features cuda -- verify configs/qwen3.8-flash-next-nvfp4.json --bench` on spark-5 and recorded in the PR with the host and CUDA version.

## Non-goals

- **The runtime that launches the mixers.** Layer 0's attention mixer and the PLE layer's mixer use the down kernel without a combine. Wiring those, and passing the injection rows on, is part of the step runtime (SHA-774).
- **PDL or a single fused mixer kernel** with a grid barrier, which would overlap the launch boundaries (SHA-750).
- **MXFP8 HC weights** (F3, M9) and the MTP layer's BF16-norm mixers.
- **Prefill HC kernels** (M7).

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`: HC mixers get a two-kernel plan, and their combine and norm ops fold into the down kernels.
- `kernel-codegen`: the HC down and up kernels are generated with a defined layout and math, and hybrid plans generate them.
- `gpu-verification`: HC kernels get a reference, a determinism check and a per-mixer timing. The planned-only refusal is checked on an all-planned manifest, since every valid hybrid now generates kernels.

## Impact

- **Source:**
  - `src/plan.rs`: `HcGemv` and `plan_gemv_hc`, and the folded op classes;
  - `src/codegen.rs`: the `HC_DOWN` and `HC_UP` templates;
  - `src/verify.rs`: HC checks and timing;
  - a new `src/hc.rs`: host-side operands and the f64 reference.
- **Tests:** a new `tests/hc.rs`, and `tests/flash_next.rs`.
- **Plans and manifests:** BF16 plan JSON is unchanged. The Flash Next plan has 2 fewer op classes and 3 more generated kernels.
- **Dependencies:** none.
