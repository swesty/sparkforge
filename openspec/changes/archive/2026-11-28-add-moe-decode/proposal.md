# Proposal

## Why

sparkforge had no MoE routing: `gemv_router` produced logits that nothing consumed, and each routed expert was a separate GEMV launch, 8 experts × 2 per layer for Qwen3-30B-A3B (SHA-758). Flash Next had grouped NVFP4 routed GEMVs and, since SHA-768, MXFP8 shared-expert GEMVs, but nothing composed them into a layer.

The issue's open question, the router's scoring and normalization, is settled by vLLM's `qwen4_exp` and `qwen3_next` models in the fleet's serving container:
- **Router:** `FusedMoE` with the default `scoring_func="softmax"`, `routed_scaling_factor=1.0`, and `renormalize=getattr(config, "norm_topk_prob", True)`.
- **Shared expert:** gated by `sigmoid(shared_expert_gate(x))`.

## What Changes

- **Config:** `Moe.norm_topk_prob`:
  - taken from the config when it's set;
  - always true for Mixtral;
  - otherwise true for Qwen3-Next and hybrid (Flash Next) configs, as vLLM defaults it;
  - otherwise false, HF's default.

  `configs/qwen3-30b-a3b.json` gains `"norm_topk_prob": true`, as the Hub config has it.
- **Planner:**
  - `MoeRouterPlan`, when the router is a BF16 linear, hidden is a multiple of 8, there are at most 1,024 experts, and top-k is at most 32. One warp per expert.
  - `MoeLayerPlan` takes one of two paths:
    - `Bf16Fused`: BF16 routed experts and no shared expert, as in Qwen3-30B-A3B.
    - `Composed`: grouped NVFP4 routed GEMVs, MXFP8 shared gate/up and down GEMVs of the routed width, and a BF16 one-row shared gate, as in Flash Next.
  - The router note now states the routing (softmax, top-k, renormalized).
- **Codegen:**
  - `moe_router`: the router GEMV, then the last CTA ranks by a 64-bit key of logit order and inverted id (ties to the lower id). It writes the top-k ids in rank order and their softmax weights, and resets its counter.
  - `moe_gate_up`: grouped BF16 gate/up with SiLU fused, one warp per slot and row.
  - `moe_down`: grouped BF16 down with the weighted combine fused, one warp per output row.
  - For the composed path: `silu_mul` over every slot, and `moe_combine` (`Σ w_s·y_s + sigmoid(x·g)·y_shared`).
  - In a hybrid manifest, `moe_router` takes the place of `router`, and the composed kernels the place of `moe_route_topk`.
- **CPU reference:** `moe` (routing, sigmoid).
- **`verify`:**
  - The router is checked with exact ties planted at the top-k boundary and at the top, under both normalizations (the other one compiled in a second engine). Ids must be exact against the reference ranking of the GPU's logits, and weights must match its softmax.
  - The whole layer is checked stage by stage against f64, each stage from the GPU's previous output.
  - The layer is timed with the router included.
- **Estimate:** a timed `moe layer` row stands for the layer's MoE in the per-token estimate. `verify` prints the estimate from the per-expert kernels too.

## Impact

- Code: `src/config.rs`, `src/plan.rs`, `src/codegen.rs`, `src/moe.rs` (new), `src/verify.rs`, `src/estimate.rs`, `src/main.rs`, `src/lib.rs`.
- Tests: `tests/moe.rs` (new), a token-estimate test in `tests/plan.rs`, `tests/flash_next.rs` updated for the generated MoE kernels, and the Qwen3-30B-A3B golden plan.
- Follow-up: SHA-842, Flash Next's MoE fused into three launches (F9).
