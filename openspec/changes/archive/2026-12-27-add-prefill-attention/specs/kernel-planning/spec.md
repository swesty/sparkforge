# Spec Delta: kernel-planning

## ADDED Requirements

### Requirement: Sparse attention gets a prefill plan

For a hybrid model with gated heads of 256, 12 per K/V head, an index of 4 heads of 128 over groups of 4 positions, and MXFP8 prefill GEMMs for both QSA projections, the plan SHALL hold a QSA prefill plan for the planned T: the attention, index and projection widths, and the threads and shared memory of the selection and the attention. When a shape, the number of positions or the target's block limits rule it out, the plan SHALL hold no QSA prefill plan and SHALL carry a note naming each reason.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens on GB10
- **THEN** its QSA prefill plan has 4 tokens a block, a group budget of 512 and two attention blocks per SM

#### Scenario: Four K/V heads
- **WHEN** a hybrid model has 24 query heads over 4 K/V heads
- **THEN** it gets no QSA prefill plan, no QSA prefill kernel is generated, and a note names the heads

#### Scenario: Dense model
- **WHEN** Llama 3.1 8B is planned
- **THEN** its plan.json is unchanged and names no QSA prefill plan

### Requirement: A prompt chunk counts sparse attention as built

When the plan holds a QSA prefill plan, the chunk plan SHALL NOT list QSA as missing a kernel. It SHALL count the projections' values, the index queries, the rotary table and the group lists as values that live for one QSA stage only.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** its only missing kernel is GDN, and the QSA stage sets the peak of the chunk's values

#### Scenario: No QSA prefill plan
- **WHEN** the plan holds no QSA prefill plan
- **THEN** QSA is listed as missing, with the compressed keys, the raw key ring, K and V as the state it owes decode

## MODIFIED Requirements

### Requirement: A prompt chunk counts the mixers as built

When the plan holds a mixer prefill plan, the chunk plan SHALL NOT list the HyperConnection mixer as missing a kernel. It SHALL count the norm factors, the partial sums and, with 12-bit down weights, one mixer's unpacked weights as scratch that lives for one mixer only.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** its missing kernels do not name the HyperConnection mixer, and the mixer's scratch does not set the peak of the chunk's values
