## ADDED Requirements

### Requirement: MoE models carry a router plan and a layer plan

An MoE plan SHALL carry `moe_router` when its router is a BF16 linear, hidden is a multiple of 8, there are 2 to 1,024 experts and top-k is at most 32: one warp per expert, ceil(experts / 8) CTAs. With it, `moe_layer` SHALL be `Bf16Fused` for BF16 routed experts without a shared expert, `Composed` for grouped NVFP4 routed GEMVs with MXFP8 shared GEMVs of the routed width and a BF16 one-row shared gate, and absent otherwise.

#### Scenario: Qwen3-30B-A3B
- **WHEN** `configs/qwen3-30b-a3b.json` is planned
- **THEN** `moe_router` is 128 experts × 2048, top 8, renormalized, 16 CTAs, and `moe_layer` is `Bf16Fused` with 8 slots

#### Scenario: Flash Next
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `moe_router` is 512 experts × 2560, top 10, 64 CTAs, and `moe_layer` is `Composed` with 11 slots (10 routed and the shared expert)
