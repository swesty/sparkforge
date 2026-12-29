# Spec Delta

## MODIFIED Requirements

### Requirement: The layer call's shared activations are checked stage by stage

The layer check SHALL run the shared expert's separate steps on their own buffers. Their MXFP8 x and MXFP8 activation SHALL equal the host quantizer's byte for byte, the first from x and the second from the steps' BF16 activation. Their gate·up, BF16 activation and down output SHALL be below 1/64 from f64 references, the first two from the host-quantized x and the third from the steps' quantized activation. Every scratch buffer SHALL be poisoned before each call.

#### Scenario: Flash Next layer
- **WHEN** the layer check runs on a random shared expert and 4,096 tokens
- **THEN** both quantized buffers equal the host's, and the three products are below 1/64

#### Scenario: Activation not quantized again
- **WHEN** the layer call's gate·up kernel does not write the quantized activation
- **THEN** the shared activation's row fails, because the poisoned buffer is left in place

#### Scenario: x not quantized
- **WHEN** the layer call skips the quantizer of x
- **THEN** the quantized x's row fails, because the poisoned buffer is left in place

## ADDED Requirements

### Requirement: The folded shared expert equals its separate steps

The layer check SHALL require the layer call's quantized x, quantized shared activation and gated shared output to equal the separate steps' byte for byte, in both combine modes. Each folded kernel's row SHALL say how many bytes differ, and any difference SHALL fail it.

#### Scenario: Gate off by one step
- **WHEN** the folded down multiplies one token by a gate 2^-7 larger than the steps' gate
- **THEN** the `gemm_shared_down_gated` row fails and gives the number of differing bytes

#### Scenario: Gate and up swapped
- **WHEN** the folded gate·up takes SiLU of up in place of gate
- **THEN** the `gemm_shared_act` row fails

#### Scenario: Real weights
- **WHEN** `load-weights --check-moe-prefill` runs on the checkpoint
- **THEN** each checked layer's folded output equals its separate steps' byte for byte
