## MODIFIED Requirements

### Requirement: A BF16 MoE layer runs in two launches after the router

For a `Bf16Fused` layer, `moe_gate_up` SHALL write `act[s][r] = bf16(silu(g)·u)` from the f32 gate and up sums of expert `ids[s]`'s rows r and I + r, one warp per (r, s). `moe_down` SHALL write `y[h] = bf16(Σ_s w_s·(Wd[ids[s]][h]·act[s]))`, one warp per output row, each slot's dot reduced across the warp before it is weighted and added, slots in order, in f32.

#### Scenario: Qwen3-30B-A3B layer
- **WHEN** the router, `moe_gate_up` and `moe_down` run for Qwen3-30B-A3B
- **THEN** the activations match f64 from the input and the output matches f64 from the GPU's activations

#### Scenario: Cancellation inside one slot
- **WHEN** slot 0's lane partials are +2^30 and -2^30 and slot 1 contributes 1/8, both with weight 1
- **THEN** the output is BF16 1/8

## ADDED Requirements

### Requirement: A router without a layer keeps its top-k op planned

In a hybrid plan whose `moe_router` is generated but whose MoE layer is not, `moe_route_topk` SHALL be listed as `planned`.

#### Scenario: MXFP8 routed experts
- **WHEN** a Flash Next variant maps its routed experts to MXFP8, so no layer composes
- **THEN** `moe_router` is `generated` and `moe_route_topk` is `planned` in the manifest
