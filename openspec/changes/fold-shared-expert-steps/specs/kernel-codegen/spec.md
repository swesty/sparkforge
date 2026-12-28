# Spec Delta

## MODIFIED Requirements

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
- **THEN** the manifest lists `quant_mx8_rows_gate`, `gemm_shared_act`, `gemm_shared_down_gated`, `gemm_shared_gate_up`, `gemm_shared_down` and `quant_mx8_rows` once each, and no BF16 GEMM of the shared expert and no kernel that copies its weights

## ADDED Requirements

### Requirement: The shared expert at prefill runs in three launches

A layer call SHALL launch three kernels for the shared expert, in this order:
- `quant_mx8_rows_gate`: x to MXFP8, and each token's sigmoid gate;
- `gemm_shared_act`: gate·up, SiLU(gate) × up, and that activation in MXFP8;
- `gemm_shared_down_gated`: down, times the token's gate, into the accumulator.

The results SHALL equal those of the separate steps bit for bit: gate·up, the activation and the down output are each rounded to BF16 before their next use.

#### Scenario: Ragged token count
- **WHEN** the three kernels and the separate steps run on the same x and weights for 4,097 tokens
- **THEN** the quantized x, the quantized activation and the accumulator are byte-identical, and rows past 4,097 are left as they were

#### Scenario: Extreme rows
- **WHEN** x holds a row of zeros, a row near 1e-30, a row near 1e30, and rows whose gates are 0 and 1
- **THEN** the outputs are still byte-identical

#### Scenario: Two blocks per SM
- **WHEN** the two folded GEMMs are loaded on GB10
- **THEN** each uses at most 128 registers a thread and the shared memory of its plan, and two blocks of it run on one SM at once

### Requirement: Folding leaves the plain MXFP8 GEMMs unchanged

The source generated for `gemm_<linear>` of every MXFP8 prefill plan SHALL NOT depend on whether folded kernels are generated.

#### Scenario: GDN and QSA projections
- **WHEN** Flash Next is generated with and without a MoE-layer prefill plan
- **THEN** the source of its six plain MXFP8 GEMMs is byte-identical in both
