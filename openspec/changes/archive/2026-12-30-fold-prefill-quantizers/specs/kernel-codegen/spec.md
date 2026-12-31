# Spec Delta

## MODIFIED Requirements

### Requirement: The MoE prefill layer launches through one checked call

One host call SHALL run a layer's MoE for T tokens in this order:
- router GEMM;
- top-k;
- route table;
- the quantizer of x, for all experts;
- shared expert and its gated write;
- grouped `gate_up` and `down`.

It SHALL fail before the first launch when:
- T exceeds the planned tokens;
- a scratch buffer is shorter than the plan's size for T;
- the engine lacks this plan's kernels;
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
- **THEN** the manifest lists `quant_mx8_fp4_rows_gate`, `gemm_shared_act`, `gemm_shared_down_gated`, `gemm_shared_gate_up`, `gemm_shared_down` and `quant_mx8_rows` once each, and no BF16 GEMM of the shared expert and no kernel that copies its weights

### Requirement: The shared expert at prefill runs in three launches

A layer call SHALL launch three kernels for the shared expert, in this order:
- `quant_mx8_fp4_rows_gate`: x to MXFP8, x to the routed experts' NVFP4 rows, and each token's sigmoid gate;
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

## ADDED Requirements

### Requirement: Prefill stages write MXFP8 where an MXFP8 GEMM reads their output

Codegen SHALL generate a form of `gdn_prefill`, `hc_prefill_up` and `qsa_prefill_attention` that writes its output in MXFP8: `gdn_prefill_mx8`, `hc_prefill_up_mx8` and `qsa_prefill_attention_mx8`. Each SHALL write the values and scales that `quant_mx8_rows` makes of the BF16 form's output, byte for byte, and SHALL leave everything else it writes with the BF16 form's bits. Nothing past the chunk's last token MAY be written.

#### Scenario: Ragged token count
- **WHEN** each form runs on the same inputs as its BF16 form for 100 tokens
- **THEN** its values and scales are byte-identical to the quantizer's of the BF16 output, and the rows from 100 on keep their bytes

#### Scenario: Recurrent state
- **WHEN** `gdn_prefill_mx8` and `gdn_prefill` run on the same chunk
- **THEN** both leave the same bits in the recurrent state and in the convolution state

#### Scenario: NaN in the value cache
- **WHEN** a selected position's V holds a NaN byte
- **THEN** `qsa_prefill_attention_mx8` writes what the quantizer makes of the BF16 form's output, NaN included

### Requirement: The BF16 forms do not depend on the MXFP8 ones

The source of `gdn_prefill`, `hc_prefill_up` and `qsa_prefill_attention` SHALL be the same with and without their MXFP8 forms, and each MXFP8 form SHALL differ from its BF16 form only in its last step, which stores the output.

#### Scenario: Flash Next
- **WHEN** Flash Next is generated
- **THEN** the three BF16 kernels' source is byte-identical to that from before the MXFP8 forms existed

### Requirement: A prompt chunk launches no separate quantizer

A prompt chunk SHALL hand each MXFP8 GEMM of its GDN and QSA stages the rows that the stage's kernel before it wrote in MXFP8, and its MoE stages SHALL launch neither `quant_mx8_rows` nor `quant_fp4_rows`. A call that asks a mixer for MXFP8 rows under a plan without that form SHALL fail before any launch.

#### Scenario: Projections read what was written
- **WHEN** a chunk of Flash Next is bound
- **THEN** `gemm_gdn_in_proj` and `gemm_qsa_in_proj` read the attention mixer's two output buffers, and `gemm_gdn_out_proj` and `gemm_qsa_o_proj` those of their layer's kernel

#### Scenario: No form planned
- **WHEN** a model's attention and recurrent projections are BF16 and a mixer call asks for an MXFP8 output
- **THEN** the call fails before any launch and says that the plan has no kernel for it

### Requirement: One quantizer writes both formats of a MoE layer's x

`quant_mx8_fp4_rows_gate` SHALL read x once and write the bytes that `quant_mx8_rows` and `quant_fp4_rows` make of it, the latter at the routed experts' gate/up `input_scale`.

#### Scenario: Edge values
- **WHEN** x holds zeros, subnormals, values at both ends of the BF16 range and random finite bit patterns, for a token count that is not a multiple of 8
- **THEN** both outputs equal the separate quantizers' byte for byte, and nothing past the last token is written
