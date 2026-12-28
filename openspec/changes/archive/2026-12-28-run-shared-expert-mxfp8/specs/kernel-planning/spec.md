# Spec Delta

## MODIFIED Requirements

### Requirement: A grouped prefill plan carries a MoE-layer prefill plan

When a model has a grouped W4A4 prefill plan, a BF16 router, a BF16 shared-expert gate of one row and an MXFP8 shared expert, its plan SHALL also hold a MoE-layer prefill plan for the same T. That plan holds a BF16 GEMM tile for the router (N = experts, K = hidden) from the legal-configuration search at M = T, and the MXFP8 prefill GEMM plans of shared gate·up and down. Otherwise the plan SHALL carry a note naming what is missing.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens
- **THEN** its MoE-layer prefill plan holds a BF16 tile for 512 × 2,560 and the MXFP8 plans for 1,280 × 2,560 and 2,560 × 640 at M = 16,384, each fitting 101,376 B of shared memory

#### Scenario: Router stored in another format
- **WHEN** a model with a grouped prefill plan stores its router in MXFP8
- **THEN** it gets no MoE-layer prefill plan, and a note names the router and its format

#### Scenario: Shared expert without an MXFP8 prefill GEMM
- **WHEN** a model with a grouped prefill plan has a shared down projection that gets no MXFP8 prefill GEMM plan
- **THEN** it gets no MoE-layer prefill plan, and a note names that projection

### Requirement: The MoE-layer prefill plan keeps its tiles out of the dense GEMM list

The router's tile SHALL belong only to the MoE-layer prefill plan. The plan's BF16 prefill GEMM list, and the MXFP8 GEMMs `gemm_<linear>` of the shared-expert linears, SHALL stay as they are without that plan.

#### Scenario: Flash Next's MXFP8 linears
- **WHEN** Flash Next is planned for 16,384 prefill tokens
- **THEN** its BF16 prefill GEMM list is empty, the plan notes that prefill for the model is not wired yet, and the shared expert has one prefill GEMM for each of gate·up and down, the MXFP8 `gemm_shared_gate_up` and `gemm_shared_down`

### Requirement: The MoE-layer prefill plan sizes the layer's scratch

The plan SHALL give the bytes of each scratch buffer for T tokens:
- f32 logits, T × experts;
- top-k ids and weights, T × k each;
- the per-block counts;
- the route table (rows, slot rows, M-tile entries for the plan's M-tile bound, and the tile count);
- BF16 shared gate·up, activation and output rows;
- the E4M3 values and scale bytes of the quantized x and of the quantized shared activation.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens
- **THEN** the scratch includes 33,554,432 B of logits, 41,943,040 B of shared gate·up rows, 20,971,520 B of shared activations, 83,886,080 B of shared output rows, 41,943,040 + 1,310,720 B of quantized x and 10,485,760 + 327,680 B of quantized activations, and route-table space for 1,792 M-tiles
