## ADDED Requirements

### Requirement: Gated DeltaNet layers run as two kernels

A hybrid plan SHALL include a Gated DeltaNet plan when its shapes fit the kernels: a key head of 128, a value head a multiple of 16 of at most 256, conv kernel 4, value heads a multiple of key heads, and a generated fused MXFP8 `gdn_in_proj`. The plan SHALL put the conv in that GEMV's epilogue and give `gdn_recurrence` one CTA of 16 warps per value head. Otherwise those ops SHALL stay `planned`.

#### Scenario: Flash Next GDN plan
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** the plan has 16 key and 48 value heads of 128, 10,240 conv rows of 16,480, 48 CTAs of 16 warps, a sigmoid gate, a 3,145,728-byte state and a 61,440-byte conv state

#### Scenario: Shapes the kernels do not cover
- **WHEN** the Flash Next config sets a key head of 64, a value head of 136, conv kernel 3 or 40 value heads, or layer 0's `in_proj_qkv` is BF16
- **THEN** there is no GDN plan, `gdn_conv1d`, `gdn_recurrence` and `gdn_gated_norm` stay `planned` op classes, and `gemv_gdn_in_proj` has no conv epilogue

### Requirement: The conv and gated norm are part of the GDN kernels

When the GDN plan exists, the planner SHALL NOT emit `gdn_conv1d` or `gdn_gated_norm`. Their bytes SHALL be added to `gdn_in_proj` and `gdn_recurrence`, so the decode budget is the same.

#### Scenario: Flash Next GDN bytes
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `gdn_in_proj` counts 36 x (its MXFP8 weights + 204,800 conv bytes), `gdn_recurrence` 36 x (6,291,456 + 512) bytes, and the decode bytes stay 7.338 GB context-free

## MODIFIED Requirements

### Requirement: Hybrid models are planned as one op per distinct kernel

For a hybrid model the planner SHALL emit one op class per distinct shape and format, each with its
shape, weight format, instances per decode token and bytes per token, instead of one entry per
layer. Layers of one module class in different formats SHALL be separate op classes, each counted
at its own size, and projections SHALL fuse only where their formats match. Prefill tiles SHALL NOT
be planned for hybrid models yet.

#### Scenario: One layer in a different format
- **WHEN** layer 0's `in_proj_qkv` is BF16 and the other 35 are MXFP8
- **THEN** `gdn_in_proj_qkv` is MXFP8 ×35 and `gdn_in_proj_qkv_bf16` is BF16 ×1, `gdn_in_proj_z`, `gdn_in_proj_a` and `gdn_in_proj_b` are MXFP8 ×36, and `qsa_in_proj` still fuses

#### Scenario: Shared expert up projection left in BF16
- **WHEN** the 48 shared-expert `up_proj` entries are removed from the map
- **THEN** `shared_gate` (MXFP8 ×48) and `shared_up` (BF16 ×48) replace `shared_gate_up`, and both budgets grow by 76,185,600 bytes

#### Scenario: Flash Next op classes
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** 24 uniquely named op classes cover HyperConnection, Gated DeltaNet, sparse attention, MoE, PLE and `lm_head`, for example `gdn_in_proj` MXFP8 N=16480 K=2560 ×36, `qsa_in_proj` N=13952 K=2560 ×12 and `hc_down_inject` N=324 K=10240 ×96, and the decode bytes per token are 7.338 GB context-free
