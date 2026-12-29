# Spec Delta

## MODIFIED Requirements

### Requirement: The MoE-layer prefill plan sizes the layer's scratch

The plan SHALL give the bytes of each scratch buffer for T tokens:
- f32 logits, T × experts;
- top-k ids and weights, T × k each;
- the per-block counts;
- the route table (rows, slot rows, M-tile entries for the plan's M-tile bound, and the tile count);
- the shared expert's f32 gate, one per token;
- the E4M3 values and scale bytes of the quantized x and of the quantized shared activation.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens
- **THEN** the scratch includes 33,554,432 B of logits, 65,536 B of shared gates, 41,943,040 + 1,310,720 B of quantized x and 10,485,760 + 327,680 B of quantized activations, and route-table space for 1,792 M-tiles, and no BF16 rows of the shared expert

## ADDED Requirements

### Requirement: The shared width must pair whole gate and up tiles

A MoE-layer prefill plan SHALL need a shared expert whose width is a multiple of 64. Otherwise the plan SHALL carry a note naming the width, and hold no MoE-layer prefill plan.

#### Scenario: Shared width of 672
- **WHEN** a model with a grouped prefill plan has a shared expert 672 wide
- **THEN** it gets no MoE-layer prefill plan, and a note names the width 672 and the multiple of 64 it must be
