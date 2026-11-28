# Tasks

- [x] 1.1 Read vLLM `qwen4_exp` / `qwen3_next` / `FusedMoE`: softmax scoring, renormalize = norm_topk_prob (default True), routed scale 1.0, sigmoid shared gate
- [x] 1.2 Config `norm_topk_prob` with family defaults; Qwen3-30B-A3B config gains it
- [x] 1.3 Planner: `MoeRouterPlan`, `MoeLayerPlan` (`Bf16Fused`, `Composed`); routing note
- [x] 1.4 Codegen: `moe_router`, `moe_gate_up`, `moe_down`, `moe_combine`, `silu_mul` for the composed path
- [x] 1.5 CPU reference `moe` with host tests; token estimate uses a timed `moe layer`
- [x] 1.6 `verify`: router with planted ties under both normalizations; layer stage by stage; layer timing
- [x] 1.7 GB10 (spark-5): both models' `verify --bench`; mutations (weights ignored, gate/up swapped, shared gate ignored, ties to the higher id) fail
- [x] 1.8 Follow-up SHA-842 for F9; `openspec validate add-moe-decode --strict`, archive, `verify.sh`
