# Proposal: scale prefill attention scores after the dot product

## Why

`qsa_prefill_attention` multiplied each query component by `log2(e) / 16` and rounded the result to FP16 before the dot
product. Decode scales the FP32 dot product instead. Two selected keys whose exact scores are equal can then get different
weights in prefill, so a prompt chunk and decode disagree. `verify` did not catch it, because random keys have no such ties.

The review of the prefill kernels also found one gap in the plan and two in the checks, and the check of
`qsa_prefill_prep` fails a correct kernel on some seeds.

## What Changes

- **Kernel.** The query stays unscaled in FP16, which holds its BF16 values, and the FP32 scores are scaled.
- **Plan.** A chunk longer than the model's positions gets no QSA prefill plan, and a note names both numbers.
- **Checks.** A case with exactly equal scores. The NaN check fills the outputs again before its second run. Every block's list
  must be well formed. A key code further than one step from the reference passes only if a norm, sine or cosine next to a
  BF16 rounding tie gives exactly that code.

## Non-goals

Wiring the kernels into `generate`, and making the attention faster.

## Impact

`src/codegen.rs`, `src/plan.rs`, `src/qsa.rs`, `src/qsa_prefill.rs`, `src/verify/qsa_prefill.rs`. Flash Next's generated source
changes; its plan.json and the other shipped configs' output stay byte-identical.
