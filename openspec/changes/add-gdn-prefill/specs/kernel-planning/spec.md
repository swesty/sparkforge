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

When the plan holds a `gdn_prefill` plan, the chunk plan SHALL NOT list GDN as missing a kernel, and SHALL count one
convolution tail per GDN stage as scratch that lives for that stage only.

#### Scenario: Tail in the chunk arena
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** each GDN stage has a 61,440-byte tail that overlaps no value live at that stage, and QSA is the only kernel still missing

#### Scenario: No chunk kernel
- **WHEN** the plan has no `gdn_prefill` plan
- **THEN** the chunk plan lists GDN as missing, with `gdn_conv` and `gdn_state` as the state it owes decode

## MODIFIED Requirements

### Requirement: A prompt chunk counts the mixers as built

When the plan holds a mixer prefill plan, the chunk plan SHALL NOT list the HyperConnection mixer as missing a kernel. It SHALL count the norm factors, the partial sums and, with 12-bit down weights, one mixer's unpacked weights as scratch that lives for one mixer only.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** its missing kernels do not name the mixer, and the mixer's scratch does not raise the peak set by the PLE stage
