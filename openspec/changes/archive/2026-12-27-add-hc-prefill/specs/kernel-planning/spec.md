# Spec Delta: kernel-planning

## ADDED Requirements

### Requirement: HyperConnection mixers get a prefill plan

For a hybrid model with 4 residual streams, the plan SHALL hold a mixer prefill plan for the planned T: the token, K and stage counts of the down and up tiles, their shared memory, and whether decode stores the down weights in 12 bits. When the stream count, a width or the target's block limits rule it out, the plan SHALL hold no mixer prefill plan and SHALL carry a note naming each reason.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens on GB10
- **THEN** its mixer prefill plan has down tiles of 128 tokens with one block per SM and up tiles of 128 tokens by 32 columns with two

#### Scenario: Two streams
- **WHEN** a hybrid model has 2 residual streams
- **THEN** it gets no mixer prefill plan, no mixer prefill kernel is generated, and a note names the stream count

#### Scenario: Dense model
- **WHEN** Llama 3.1 8B is planned
- **THEN** its plan.json is unchanged and names no mixer prefill plan

### Requirement: A prompt chunk counts the mixers as built

When the plan holds a mixer prefill plan, the chunk plan SHALL NOT list the HyperConnection mixer as missing a kernel. It SHALL count the norm factors, the partial sums and, with 12-bit down weights, one mixer's unpacked weights as scratch that lives for one mixer only.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** its missing kernels are GDN and QSA, and the mixer's scratch does not raise the peak set by the PLE stage

## MODIFIED Requirements

### Requirement: A prompt chunk counts the input stages as built

When the plan holds an input prefill plan, the chunk plan SHALL NOT list the token embedding or the PLE as missing a kernel, and SHALL count the PLE's decoded rows, keys, values and new ring rows as scratch that lives for that stage only.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** its missing kernels name neither the token embedding nor the PLE
