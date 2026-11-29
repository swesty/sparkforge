## Why

codex-review left three follow-ups on the Gated DeltaNet recurrence (`gdn_recurrence`):

- **A huge q or k zeroed the head.** The kernel squared the BF16 q and k in FP32 before the L2 norm. For q[0] = 2^64 the sum of squares is 2^128, past FP32, so the norm's reciprocal was 0 and the head's output was 0 where f64 gives about 1/2. A huge k zeroed the state update the same way.
- **An extreme gate wrote NaN into the state.** The kernel formed `g = -exp(A_log) softplus(a + dt_bias)` as a product. For A_log = 128 and a = -128, `exp(128)` is past FP32 and `softplus(-128)` underflows to 0, so the product is NaN, which then stays in the state for every later token. The true g is -1.
- **The spec never stated the update order.** The requirement said "step the FP32 state", so the residual `beta (v - h k)` could be taken from the prior state or the decayed one. The two differ (from a prior state of 1 along the key, with v = 0 and decay and beta both 1/2: 1/4 versus 0), and a kernel and its f64 verifier could agree on the wrong one.

The fork (vLLM `0.1.dev21553+gab86b7073` in the spark-5 serving image; `third_party/flash_linear_attention/ops/fused_recurrent.py`, packed decode kernel, lines 318-335) has both overflows: its packed decode kernel, run once under the Triton interpreter, returns o = 0 for q[0] = 2^64 and a NaN state for A_log = 128, a = -128. It decays first (line 331), then takes the residual (332). Neither overflow trigger occurs in real decode, where q and k are SiLU outputs and A_log is a learned decay of a few units.

## What Changes

- **L2 norms.** When a warp's largest |q| (or |k|) is 2^57 or more, the kernel scales the vector by an exact 2^-e before squaring and scales eps by 2^-2e, so eps stays inside the root. Below 2^57 both scales are 1 and the arithmetic is unchanged. This is the same rescaling the gated norm already uses.
- **Decay gate.** The kernel forms g as `-exp(A_log + log softplus(x))`, with log softplus(x) = log x above 20 (softplus is linear there) and x below -20 (softplus(x) = e^x to FP32 precision). g is finite whenever the true value is, and a g past FP32 decays the state to 0 rather than NaN.
- **Spec.** The codegen requirement states the transition `h = exp(g) h; h += beta (v - h k) k^T`, with the residual from the decayed state, and a scenario pins it to the fork's own values.
- **`verify`.** Three more crafted single steps (a 2^64 q, a 2^64 k, and A_log = 128 with a = -128), and every crafted step now runs into a second slot (whose source must stay untouched) and then in place.

## Impact

- Specs: kernel-codegen (MODIFIED and ADDED), gpu-verification (MODIFIED).
- Code: `src/codegen.rs` (the recurrence kernel), `src/verify.rs`, `tests/gdn.rs`, README.
- On a GB10 the recurrence keeps its time (27.8 µs against the 35 µs bar) and uses 62 registers with no spills.
