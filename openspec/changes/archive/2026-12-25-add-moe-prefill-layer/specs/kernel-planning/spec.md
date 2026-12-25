# Spec Delta: kernel-planning

## ADDED Requirements

### Requirement: A grouped prefill plan carries a MoE-layer prefill plan

When a model has a grouped W4A4 prefill plan, a BF16 router, a BF16 shared-expert gate of one row and an MXFP8 shared expert, its plan SHALL also hold a MoE-layer prefill plan for the same T. That plan holds three BF16 GEMM tiles from the legal-configuration search at M = T: the router (N = experts, K = hidden), shared gate·up (N = 2 × shared width, K = hidden) and shared down (N = hidden, K = shared width). Otherwise the plan SHALL carry a note naming what is missing.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens
- **THEN** its MoE-layer prefill plan holds tiles for 512 × 2,560, 1,280 × 2,560 and 2,560 × 640 at M = 16,384, each fitting 101,376 B of shared memory

#### Scenario: Router stored in another format
- **WHEN** a model with a grouped prefill plan stores its router in MXFP8
- **THEN** it gets no MoE-layer prefill plan, and a note names the router and its format

### Requirement: The MoE-layer prefill plan keeps its tiles out of the dense GEMM list

The router and shared-expert tiles SHALL belong only to the MoE-layer prefill plan. The plan's prefill GEMM list, and the `gemm_<linear>` entries for the MXFP8 shared-expert linears, SHALL stay as they are without that plan.

#### Scenario: Flash Next's MXFP8 linears
- **WHEN** Flash Next is planned for 16,384 prefill tokens
- **THEN** the plan still notes that its prefill GEMM tiles are not planned, and `gemm_shared_gate_up` is not generated

### Requirement: The MoE-layer prefill plan routes in blocks of 32 tokens

The routing kernels SHALL split a chunk into blocks of 32 tokens. The plan SHALL record the block count for T, ceil(T / 32), and the per-block expert counts that need: block count × experts u32 values.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens
- **THEN** the plan records 512 route blocks and 262,144 per-block counts

### Requirement: The MoE-layer prefill plan sizes the layer's scratch

The plan SHALL give the bytes of each scratch buffer for T tokens:
- f32 logits, T × experts;
- top-k ids and weights, T × k each;
- the per-block counts;
- the route table (rows, slot rows, M-tile entries for the plan's M-tile bound, and the tile count);
- BF16 shared gate·up, activation and output rows.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens
- **THEN** the scratch includes 33,554,432 B of logits, 41,943,040 B of shared gate·up rows, 20,971,520 B of shared activations and 83,886,080 B of shared output rows, and route-table space for 1,792 M-tiles
