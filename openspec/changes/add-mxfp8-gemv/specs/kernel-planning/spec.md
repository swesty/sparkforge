## ADDED Requirements

### Requirement: MXFP8 decode GEMVs take one row per warp

An MXFP8 linear with K a multiple of 32 that is not a routed-expert linear SHALL get the MXFP8 GEMV plan: 8 warps per block, 1 row per warp, a grid of ceil(N/8) blocks, and the BF16 activation staged in shared memory (2*K bytes). When 2*K exceeds the per-block shared-memory limit, the plan SHALL note it as for a BF16 GEMV. A routed-expert MXFP8 linear SHALL keep the BF16-shaped plan with no MXFP8 GEMV, because it needs a grouped kernel. The plan JSON of a BF16 GEMV SHALL NOT gain an MXFP8 field.

#### Scenario: Flash Next fused GDN projection
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `gdn_in_proj` (N 16,480, K 2560) is an MXFP8 GEMV with 8 warps, 1 row per warp, a grid of 2060 and 5,120 B of shared memory

#### Scenario: MXFP8 routed experts
- **WHEN** the Flash Next config maps every routed-expert entry to MXFP8
- **THEN** `expert_gate_up` and `expert_down` have neither an NVFP4 nor an MXFP8 GEMV plan

### Requirement: Input projections that share an input are one GEMV

The Gated DeltaNet input projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`) SHALL be one op class `gdn_in_proj`, and the sparse-attention input projections (`q_proj`, `k_proj`, `v_proj`, `indexer.index_qk_proj`) one op class `qsa_in_proj`, over their stacked rows in that order, when in every layer all four share one format and the stacked rows keep any decode kernel a member would have alone. Otherwise each SHALL be its own class, and the plan SHALL note why.

#### Scenario: Flash Next
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `gdn_in_proj` is N 16,480 (10,240 + 6,144 + 48 + 48) and `qsa_in_proj` is N 13,952 (12,288 + 512 + 512 + 640), and none of their members is an op class

#### Scenario: Members in different formats
- **WHEN** layer 0's `in_proj_qkv` is BF16 and every other GDN input projection is MXFP8
- **THEN** there is no `gdn_in_proj`, its members are separate op classes, and the plan notes that the members of `gdn_in_proj` differ in format

#### Scenario: Fusion would cost a kernel
- **WHEN** all four GDN input projections are NVFP4 in every layer, so q/k/v (10,240 rows) and z (6,144) tile 64 rows but the stacked 16,480 do not
- **THEN** there is no `gdn_in_proj`, `gemv_gdn_in_proj_qkv` and `gemv_gdn_in_proj_z` are generated NVFP4 GEMVs, and the plan notes that the stacked rows would lose a decode kernel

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
- **THEN** 28 uniquely named op classes cover HyperConnection, Gated DeltaNet, sparse attention, MoE, PLE and `lm_head`, for example `gdn_in_proj` MXFP8 N=16480 K=2560 ×36 and `qsa_in_proj` N=13952 K=2560 ×12, and the decode bytes per token are the same as with the projections unfused (7.338 GB context-free)
