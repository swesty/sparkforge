# Spec Delta

## ADDED Requirements

### Requirement: The shared expert at prefill runs on the checkpoint's MXFP8 weights

At prefill the shared expert SHALL read the MXFP8 weight bytes that decode reads, with no other copy of them. For each token it SHALL quantize x to MXFP8, run the gate·up GEMM, take SiLU of gate times up rounded to BF16, quantize that, and run the down GEMM. Its output SHALL be gated by `sigmoid(x · w_gate)`, with x in BF16, and written into the layer accumulator before the routed experts add into it.

#### Scenario: Shared gate closed
- **WHEN** a token's shared gate logit is -200 and its shared output is finite
- **THEN** the token's layer output equals its routed sum alone

#### Scenario: Shared output seeds the accumulator
- **WHEN** a layer call whose shared and routed contributions are all finite starts on an accumulator holding NaN
- **THEN** no NaN reaches the output, because the gated shared output overwrites the accumulator before any routed add

#### Scenario: Flash Next's kernels
- **WHEN** Flash Next is generated with a MoE-layer prefill plan
- **THEN** the manifest lists `gemm_shared_gate_up`, `gemm_shared_down` and `quant_mx8_rows` once each, and no BF16 GEMM of the shared expert and no kernel that copies its weights

## MODIFIED Requirements

### Requirement: The MoE prefill layer launches through one checked call

One host call SHALL run a layer's MoE for T tokens in this order:
- router GEMM;
- top-k;
- route table;
- shared expert and its gated write;
- the grouped quantizer, `gate_up` and `down`.

It SHALL fail before the first launch when:
- T exceeds the planned tokens;
- a scratch buffer is shorter than the plan's size for T;
- the engine did not compile this plan's kernels;
- the shared expert's weights, its GEMM kernels or the expert buffers belong to another layer shape.

#### Scenario: Chunk larger than planned
- **WHEN** 16,385 tokens are passed to a layer call planned for 16,384
- **THEN** it fails before any launch, naming both lengths

#### Scenario: Expert buffer smaller than its check was told
- **WHEN** a layer's `down.weight` holds 4 KiB but its check was given the plan's size
- **THEN** the call fails before any launch, naming the layer, the buffer and both sizes

#### Scenario: Logits buffer one element short
- **WHEN** the logits scratch holds 16,384 × 512 - 1 floats
- **THEN** the call fails before any launch, naming the buffer and both sizes

#### Scenario: Shared weights of another shape
- **WHEN** the shared down projection's scales hold one row fewer than the plan's 2,560
- **THEN** the call fails before any launch, naming the layer, the buffer and both sizes

## REMOVED Requirements

### Requirement: The shared expert at prefill runs on its BF16 copy
**Reason**: The MXFP8 prefill GEMMs read the checkpoint's bytes and are about twice as fast on these shapes.
**Migration**: "The shared expert at prefill runs on the checkpoint's MXFP8 weights" keeps its gating and seeding scenarios.
