## MODIFIED Requirements

### Requirement: MoE models carry a router plan and a layer plan

An MoE plan SHALL carry `moe_router` when its router is a BF16 linear, hidden is a multiple of 8, there are 2 to 1,024 experts and top-k is at most 32: one warp per expert, ceil(experts / 8) CTAs. With it, `moe_layer` SHALL be `Bf16Fused` for BF16 routed experts without a shared expert, `MixedFused` or `Composed` for grouped NVFP4 routed GEMVs with MXFP8 shared GEMVs of the routed width and a BF16 one-row shared gate, and absent otherwise.

#### Scenario: Qwen3-30B-A3B
- **WHEN** `configs/qwen3-30b-a3b.json` is planned
- **THEN** `moe_router` is 128 experts × 2048, top 8, renormalized, 16 CTAs, and `moe_layer` is `Bf16Fused` with 8 slots

#### Scenario: Flash Next
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `moe_router` is 512 experts × 2560, top 10, 64 CTAs, and `moe_layer` is `MixedFused` with 11 slots (10 routed and the shared expert)

## ADDED Requirements

### Requirement: A mixed MoE layer fuses when its tiles pair

A mixed layer SHALL be `MixedFused` when hidden and the expert width are multiples of 64 and 2 × max(hidden, width) bytes fit a block's shared memory, else `Composed`. Each launch's routed splits SHALL put about 20 warps per SM on its routed units (gate/up tile pairs, down tiles), with at least 4 K tiles per split. The shared expert SHALL add width + 1 gate/up warps and one down warp per row, 8 warps per CTA.

#### Scenario: Flash Next geometry
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** gate/up has 10 splits of 16 K tiles (125 routed and 81 shared CTAs) and down 3 splits of 14 (150 routed and 320 shared CTAs)

#### Scenario: Composed fallback
- **WHEN** Flash Next is planned with expert width 672, or for a target with 4 KiB of shared memory per block
- **THEN** `moe_layer` is `Composed`, and `silu_mul` and `moe_combine` are generated in place of the F9 kernels
