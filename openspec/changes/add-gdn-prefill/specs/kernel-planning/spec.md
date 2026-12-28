# Spec Delta

## ADDED Requirements

### Requirement: Gated DeltaNet layers have a prompt-chunk plan

A plan with a GDN decode plan, a value head of 128 and a planned prefill GEMM for `gdn_in_proj` SHALL hold a `gdn_prefill`
plan: one CTA per value head, 8 state warps, 8 preparation warps, blocks of 16 tokens, and its shared-memory and
convolution-tail bytes. It SHALL exist only when an input row is a whole number of 16-byte words and the shared memory fits
the target. A GDN model without it SHALL get a note naming the condition that fails.

#### Scenario: Flash Next chunk plan
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `gdn_prefill` has 48 CTAs of 16 warps, blocks of 16 tokens, at most 101,376 bytes of shared memory and a 61,440-byte convolution tail

#### Scenario: A value head the chunk kernel does not cover
- **WHEN** the Flash Next config sets a value head of 64
- **THEN** the GDN decode plan stays, there is no `gdn_prefill` plan, and a note says the chunk kernel needs value heads of 128

#### Scenario: Models without GDN layers
- **WHEN** any other shipped config is planned and emitted
- **THEN** its plan.json and generated source are byte-identical to those before this change

### Requirement: A prompt chunk counts Gated DeltaNet as built

When the plan holds a `gdn_prefill` plan, the chunk plan SHALL NOT list GDN as missing a kernel. It SHALL count the
projections' values, their quantized inputs and one convolution tail per GDN stage as values that live for that stage only.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** no stage is missing a kernel, each GDN stage has a 61,440-byte tail that overlaps no value live at that stage, and the GDN stage sets the peak of the chunk's values

#### Scenario: No chunk kernel
- **WHEN** the plan has no `gdn_prefill` plan
- **THEN** the chunk plan lists GDN as missing, with `gdn_conv` and `gdn_state` as the state it owes decode

## MODIFIED Requirements

### Requirement: A prompt chunk counts sparse attention as built

When the plan holds a QSA prefill plan, the chunk plan SHALL NOT list QSA as missing a kernel. It SHALL count the projections' values, the index queries, the rotary table and the group lists as values that live for one QSA stage only.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** its missing kernels do not name QSA, and the QSA stage's values overlap no value live at that stage

#### Scenario: No QSA prefill plan
- **WHEN** the plan holds no QSA prefill plan
- **THEN** QSA is listed as missing, with the compressed keys, the raw key ring, K and V as the state it owes decode
