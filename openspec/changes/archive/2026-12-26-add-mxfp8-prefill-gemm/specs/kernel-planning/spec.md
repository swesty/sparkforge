## ADDED Requirements

### Requirement: MXFP8 linears get a prefill GEMM plan

For every linear stored in MXFP8 as one matrix (not routed experts) with K a multiple of 128 and N a multiple of 8, the planner SHALL record a prefill GEMM plan of 128 x 128 x 64 tiles, 2 stages and 8 warps, with its shared-memory bytes and its blocks per SM: at most 2, and no more than the target's shared memory, threads and registers allow. N need not be a multiple of the tile.

#### Scenario: Flash Next
- **WHEN** Flash Next is planned for 16,384 prefill tokens on GB10
- **THEN** `gdn_in_proj`, `gdn_out_proj`, `qsa_in_proj`, `qsa_o_proj`, `shared_gate_up` and `shared_down` each get the tile with 34,832 bytes and 2 blocks per SM

#### Scenario: N the tile does not divide
- **WHEN** `gdn_in_proj` (N = 16,480) is planned for 16,384 tokens
- **THEN** its grid is 128 x 129 blocks

#### Scenario: No MXFP8 linear
- **WHEN** Llama 3.1 8B is planned
- **THEN** its plan.json is unchanged and names no MXFP8 GEMM

### Requirement: An MXFP8 linear without a prefill tile is noted

When an MXFP8 linear's shape or the target's limits rule the tile out, the planner SHALL plan no prefill GEMM for it, add a note naming the linear, and still plan everything else.

#### Scenario: Target too small
- **WHEN** Flash Next is planned for a target with 20,000 bytes of shared memory per block
- **THEN** no MXFP8 GEMM is planned, and a note names `gdn_in_proj`

### Requirement: MXFP8 prefill tiles walk N inside an L2 group

Each MXFP8 prefill plan SHALL carry `group_n`, the most N tiles whose E4M3 weight tiles plus the A tiles of one wave spread over them fit half of L2, or, when none fits, the group with the smallest such working set.

#### Scenario: Flash Next on GB10
- **WHEN** Flash Next is planned for GB10
- **THEN** `group_n` is 35 for `gdn_in_proj` and `qsa_in_proj`, 8 for `gdn_out_proj` and `qsa_o_proj`, 10 for `shared_gate_up` and 20 for `shared_down`

## MODIFIED Requirements

### Requirement: The MoE-layer prefill plan keeps its tiles out of the dense GEMM list

The router and shared-expert tiles SHALL belong only to the MoE-layer prefill plan. The plan's BF16 prefill GEMM list, and the MXFP8 GEMMs `gemm_<linear>` of the shared-expert linears, SHALL stay as they are without that plan.

#### Scenario: Flash Next's MXFP8 linears
- **WHEN** Flash Next is planned for 16,384 prefill tokens
- **THEN** its BF16 prefill GEMM list is empty, the plan notes that prefill for the model is not wired yet, and `gemm_shared_gate_up` (MXFP8) and `gemm_moe_shared_gate_up` (the layer's, on the BF16 copy) are both generated
