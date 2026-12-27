# Spec Delta: kernel-planning

## ADDED Requirements

### Requirement: The token embedding and PLE get a prefill plan

For a hybrid model whose token embedding and PLE key and value projections are BF16 and whose n-gram table is packed NVFP4, the plan SHALL hold an input prefill plan for the planned T: a BF16 GEMM tile for each projection whose BN divides N, the block counts of the row and apply kernels, and the convolution's taps and dilation. When a format, a width or a tile rules any part out, the plan SHALL hold none of it and SHALL carry a note naming each reason.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens on GB10
- **THEN** its input prefill plan holds tiles for 10,240 × 2,560 and 2,560 × 2,560, 288 apply blocks and 4 taps 3 tokens apart

#### Scenario: BF16 embedding replaced
- **WHEN** a hybrid model's token embedding is stored in another format
- **THEN** it gets no input prefill plan, no input prefill kernel is generated, and a note names the embedding's format

#### Scenario: Dense model
- **WHEN** Llama 3.1 8B is planned
- **THEN** its plan.json is unchanged and names no input prefill plan

### Requirement: A prompt chunk counts the input stages as built

When the plan holds an input prefill plan, the chunk plan SHALL NOT list the token embedding or the PLE as missing a kernel, and SHALL count the PLE's decoded rows, keys, values and new ring rows as scratch that lives for that stage only.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** its missing kernels are the HyperConnection mixer, GDN and QSA
