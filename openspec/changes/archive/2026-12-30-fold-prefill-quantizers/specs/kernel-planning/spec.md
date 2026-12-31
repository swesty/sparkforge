# Spec Delta

## MODIFIED Requirements

### Requirement: A prompt chunk counts Gated DeltaNet as built

When the plan holds a `gdn_prefill` plan, the chunk plan SHALL NOT list GDN as missing a kernel. It SHALL count the
projections' values, the recurrent layer's output in MXFP8 and one convolution tail per GDN stage as values that live for that stage only.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** no stage is missing a kernel, each GDN stage has a 61,440-byte tail that overlaps no value live at that stage, and no value holds a BF16 copy of a row that an MXFP8 GEMM reads

#### Scenario: No chunk kernel
- **WHEN** the plan has no `gdn_prefill` plan
- **THEN** the chunk plan lists GDN as missing, with `gdn_conv` and `gdn_state` as the state it owes decode

## ADDED Requirements

### Requirement: The mixer's MXFP8 form is planned where a GEMM reads it

The mixer prefill plan SHALL say that its MXFP8 form is needed when `gdn_in_proj` or `qsa_in_proj` has a planned MXFP8 GEMM, under its plain name or with a format suffix, and the chunk plan SHALL then size the attention mixer's output in MXFP8: a byte a value and a byte a block of 32. The MoE mixer's output SHALL stay BF16.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** each attention mixer's output takes 43,253,760 bytes and each MoE mixer's 83,886,080

#### Scenario: BF16 projections
- **WHEN** a model's attention and recurrent projections are BF16
- **THEN** its mixer plan does not ask for the form, and `hc_prefill_up_mx8` is not generated
