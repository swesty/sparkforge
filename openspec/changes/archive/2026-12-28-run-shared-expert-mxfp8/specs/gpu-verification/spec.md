# Spec Delta

## ADDED Requirements

### Requirement: The layer call's shared activations are checked stage by stage

The layer check SHALL compare the call's MXFP8 x and MXFP8 shared activation byte for byte with the host quantizer's, the first from x and the second from the call's own BF16 activation. It SHALL compare the call's gate·up rows, its BF16 activation and its down output with f64 references, the first two from the host-quantized x and the third from the call's quantized activation, each below 1/64. Every scratch buffer SHALL be poisoned before each call.

#### Scenario: Flash Next layer
- **WHEN** the layer check runs on a random shared expert and 4,096 tokens
- **THEN** both quantized buffers equal the host's, and the three products are below 1/64

#### Scenario: Activation not quantized again
- **WHEN** the layer call skips the second quantizer
- **THEN** the shared activation's row fails, because the poisoned buffer is left in place

#### Scenario: x not quantized
- **WHEN** the layer call skips the first quantizer
- **THEN** the quantized x's row fails, because the poisoned buffer is left in place

## MODIFIED Requirements

### Requirement: The MoE prefill layer is checked against a staged f64 reference

`verify --moe-routes` SHALL run a whole layer call in ordered mode on a 4,096-token chunk (the plan's chunk if smaller) and compare its output with an f64 reference. The reference takes the device's ids and routing weights, its quantized shared activations, the shared expert's MXFP8 weights and the routed experts, and SHALL agree below 1/64. The atomic mode SHALL agree with the ordered one within its bound, column by column.

#### Scenario: A plan of another chunk size
- **WHEN** the verified plan is not 16,384 tokens
- **THEN** the layer check runs on that plan's own kernels, at its chunk if under 4,096 tokens, and again on kernels generated for 16,384 tokens, which also replay the route tables and run the bench

#### Scenario: Flash Next layer
- **WHEN** the layer check runs on random experts, a random shared expert and router, and 4,096 tokens
- **THEN** the ordered output's largest difference from the reference, over the largest magnitude among the reference values checked, is below 1/64 (so an all-zero reference admits only a zero output, and a NaN or infinite difference fails), a repeat is bitwise identical, and the atomic output is within its bound of the ordered one

#### Scenario: Atomic adds round at the running sum
- **WHEN** a token's routed rows partly cancel its shared output, or its running sums round past a power of two above the exact sum
- **THEN** the atomic bound for a column is (nz + 1) half-steps plus each row's own BF16 rounding plus the ordered f32 sum's error, with the half-step taken at U = (1 + 2^-8)^(k+1) × (|seed| + Σ|row|), which bounds every rounded running sum in any order; nz counts rows that are not zero in BF16

#### Scenario: Shared expert left out
- **WHEN** the layer call skips the shared expert's write
- **THEN** the layer row fails, naming the first token whose shared part is missing

### Requirement: Real-weight MoE prefill matches decode

`load-weights --check-moe-prefill` SHALL load the checkpoint, then run one MoE prefill layer call for layers 0 and 47 on 64 random tokens of unit RMS. Each token SHALL be compared, stage by stage, with the decode MoE kernels run on that token alone. Where the ids agree, both stages SHALL pass. Differing ids SHALL count only as a reported cutoff tie within the logit bound.

#### Scenario: Flash Next checkpoint
- **WHEN** the check runs on spark-5 with the reference checkpoint loaded
- **THEN** both layers pass, and it prints the largest difference and the number of tokens with a cutoff tie

#### Scenario: The comparison is staged on the prefill's rounding
- **WHEN** a token is compared
- **THEN** decode's `gate_up` takes x rounded to NVFP4 at the layer's gate/up `input_scale` (the shared slot takes x rounded to MXFP8, and the shared gate takes x), and each routed slot's stored intermediate row is within 3 steps of decode's activation, a step being the row block's E4M3 scale times the expert's `down` `input_scale`, and each block's scale is one the prefill's quantizer could pick near decode's block and could pair with the block's largest code, so a block of scale byte 0 holds only zero codes
- **AND** the prefill's BF16 shared activation differs from decode's by less than 1/64 of decode's largest value for that token, and the stored quantized one equals the host quantizer's of it, byte for byte
- **AND** decode's `down` takes the stored routed rows and the stored shared activation, dequantized, and each token's largest difference between the prefill's ordered-mode output and decode's, over the largest magnitude of decode's output for that token, is held below 1/64 (zero or NaN as above)
- **AND** the prefill's atomic-mode output is held to the atomic bound against its ordered output
- **AND** the difference from plain W4A16 decode (about 0.1 on Flash Next) and the count of intermediate values rounded differently are printed for information

## REMOVED Requirements

### Requirement: The BF16 shared copy is checked bitwise
**Reason**: There is no copy.
**Migration**: "The layer call's shared activations are checked stage by stage" checks the stages that replace it. The GEMMs keep their own checks on every scale and code.
