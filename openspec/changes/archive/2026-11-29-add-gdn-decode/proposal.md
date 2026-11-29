# Proposal

## Why

36 of Qwen3.8 Flash Next's 48 layers are Gated DeltaNet (GDN) layers: linear attention with a fixed-size FP32 state per value head.

- **Bytes:** one GDN layer reads 127.8 MB per decode token. The GDN projections are 2,153 MB per token (29% of decode bytes), and the recurrent state read and written is 227 MB per token.
- **Launches:** a naive engine issues about 18 launches per GDN layer.
- **The gap:** sparkforge generates the fused MXFP8 input projection (`gemv_gdn_in_proj`) and `out_proj`, but the conv1d, the recurrence and the gated RMSNorm are `planned`.

## What Changes

Two kernels per GDN layer, following the fork's decode path (vLLM `qwen_gdn_linear_attn.py`: `causal_conv1d_update`, `fused_recurrent_gated_delta_rule_packed_decode` and the gated `layer_norm_fwd`) and its BF16 rounding points.

- **`gemv_gdn_in_proj` with a conv1d epilogue (fusion F4).** The fused MXFP8 GEMV over q, k, v, z, a and b (16,480 x 2560) runs its 10,240 q, k and v rows through the depthwise causal conv1d (kernel 4) and SiLU: `bf16(silu(c0 w0 + c1 w1 + c2 w2 + p w3))` over the three previous BF16 projections and this step's. It shifts the BF16 conv state (`[10240][3]`) by one. The z, a and b rows are stored as projected.
- **`gdn_recurrence` (fusion F5).** One CTA per value head (48 CTAs of 16 warps). It L2-normalizes q and k, computes the gates `g = -exp(A_log) softplus(a + dt_bias)` and `beta = sigmoid(b)`, steps the 128 x 128 FP32 state (`h = exp(g) h; d = beta (v - h k); h += d k^T; o = bf16(h q)`), then applies the gated RMSNorm `bf16(o rstd w sigmoid(z))` over the head's 128 outputs.
- **The ticket's unknowns, resolved from the fork:**
  - The gating formula is as above, with softplus linear above 20.
  - The L2 norm puts eps 1e-6 inside the square root, and q is then scaled by 128^-1/2.
  - The output gate is `sigmoid(z)`, not `silu(z)`: Flash Next's `output_gate_type` is `sigmoid`, and the gated norm uses it.
- **Where the L2 norm and gates run.** They run in the recurrence, not in the GEMV epilogue as the ticket sketched. The fork computes them there too. In the GEMV, a per-head L2 norm would need a reduction across 16 CTAs, while the recurrence already holds each head's q and k.
- **Room for rollback.** Both kernels take separate input and output state pointers, which may alias (in place) or point at two slots (a snapshot for MTP rollback).
- **Planner.** A `GdnPlan` is made when the shapes fit the kernels. The `gdn_conv1d` op class folds into `gdn_in_proj`, and `gdn_gated_norm` into `gdn_recurrence`, with the same bytes. Flash Next goes from 26 to 24 op classes, with identical decode bytes.
- **Verification.**
  - `verify` runs the full MXFP8 check on `gemv_gdn_in_proj`, reading the q, k and v projections from the conv state.
  - It checks the conv over three steps: two in place, and one into a second slot.
  - It runs `gdn_recurrence` for 1,000 steps against an f64 reference, checking every step's output and reporting the state drift at steps 1, 10, 100 and 1,000.
  - With `--bench`, it times the recurrence over rotated states against the 35 µs bar.

**Expected GB10 effect.** A spark-5 prototype measured the recurrence at 29.4–30.6 µs per layer, about 210 GB/s on its 6.3 MB of state, and the conv epilogue left the 42 MB input GEMV at its MXFP8 bandwidth. At 28 µs, the recurrence costs 1.0 ms of a token over 36 layers.

## Non-goals

- **The runtime** that stacks the four input projections into one buffer, holds the per-sequence conv and recurrent state, and launches the kernels in order (SHA-774).
- **A split-K partial `out_proj` in the recurrence**, with a last-CTA reduce: same bytes, one launch fewer. It is optional in the ticket.
- **MTP rollback itself:** the speculative-decoding ticket. These kernels only take two state slots.
- **Prefill** (chunked gated delta rule, M7).

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`: GDN layers get a two-kernel plan, and their conv and gated-norm ops fold into those kernels.
- `kernel-codegen`: the conv epilogue and the recurrence kernel are generated with a defined layout and math.
- `gpu-verification`: the conv epilogue and the recurrence get f64 checks, a 1,000-step drift report, and a timing against 35 µs.

## Impact

- **Source:**
  - `src/plan.rs`: `GdnPlan`, `plan_gdn` and the folded op classes;
  - `src/codegen.rs`: the conv epilogue of `GEMV_MX8` and the `GDN_REC` template;
  - `src/verify.rs`: the conv and recurrence checks;
  - a new `src/gdn.rs`: host-side operands and the f64 reference.
- **Tests:** a new `tests/gdn.rs`, and `tests/flash_next.rs`.
- **Plans and manifests:** BF16 plan JSON is unchanged. The Flash Next plan has 2 fewer op classes and one more generated kernel, and `gemv_gdn_in_proj` takes three more arguments.
- **Dependencies:** none.
