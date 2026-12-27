## MODIFIED Requirements

### Requirement: MXFP8 linears get a prefill GEMM plan

For every linear stored in MXFP8 as one matrix (not routed experts) with K a multiple of 128 and N a multiple of 8, the planner SHALL record a prefill GEMM plan of 128 x 128 x 64 tiles, 2 stages and 8 warps, with `scale_bytes`, the bytes of a row's block scales per copy (16 when K is a multiple of 512, else 4), its shared-memory bytes and its blocks per SM: at most 2, and no more than the target's shared memory, threads and registers allow. N need not be a multiple of the tile.

#### Scenario: Flash Next
- **WHEN** Flash Next is planned for 16,384 prefill tokens on GB10
- **THEN** `gdn_in_proj`, `gdn_out_proj`, `qsa_in_proj`, `qsa_o_proj` and `shared_gate_up` each get the tile with 16-byte scale copies and 40,976 bytes, `shared_down` (K = 640) gets it with 4-byte copies and 34,832 bytes, and all six have 2 blocks per SM

#### Scenario: N the tile does not divide
- **WHEN** `gdn_in_proj` (N = 16,480) is planned for 16,384 tokens
- **THEN** its grid is 128 x 129 blocks

#### Scenario: No MXFP8 linear
- **WHEN** Llama 3.1 8B is planned
- **THEN** its plan.json is unchanged and names no MXFP8 GEMM
