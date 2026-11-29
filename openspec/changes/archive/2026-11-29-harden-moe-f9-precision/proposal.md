## Why

codex-review approved the F9 MoE layer hardening with six remaining edge cases:

- The shared gate/up epilogue narrowed `mx8_dot`'s f64 sums to f32 while both were below 2^100. A tiny operand then rounded to 0 before the multiply: g = 2^-150 with u = 2^90 gave 0 where f64 gives BF16 2^-61.
- The down combine narrowed a shared row below 2^100 to f32 before gating it, so a close cancellation lost its residual: routed -0.5, gate 0.5 and row 1 + 2^-25 gave 0 instead of 2^-26.
- The combine multiplied the shared row by the gate even when the gate was 0, so an infinite shared row turned the routed-only output into NaN.
- `verify`'s routed-only launch wrote into the previous launch's output without sentinels, so a kernel that wrote nothing for a zero gate could pass.
- The tail check placed a second full-size routed gate/up bank (about 0.9 GB for Flash Next) while the normal buffers were still allocated.
- The BF16 fused layer's shared memory, 2 × top-k × width, was computed in u32: top-k 32 and width 2^26 wrapped to 0 and admitted a `moe_down` that cannot launch.

## What Changes

- The shared epilogue computes SiLU·up in f64 from its f64 sums, always.
- The down combine gates the f64 shared row and adds it to the routed sum in f64 (one fma), rounded once to BF16. With a zero gate it writes the routed sum alone, without reading the shared row; arrivals and counter resets are unchanged.
- `verify` sets the routed-only output to sentinels and requires every output to be overwritten.
- `verify`'s tail fixtures use one routed expert (every slot reads expert 0), and add the tiny shared operands, the two cancellations, and a zero gate over an infinite shared row.
- The MoE layer planner computes shared-memory needs in u64.

## Impact

- Specs: kernel-codegen, gpu-verification and kernel-planning (MODIFIED and ADDED).
- Code: `src/codegen.rs`, `src/verify.rs`, `src/plan.rs`, `tests/plan.rs`.
- The bundled plans are unchanged. The shared epilogue's f64 SiLU runs on one lane per shared row and the f64 combine on one fma per output row.
