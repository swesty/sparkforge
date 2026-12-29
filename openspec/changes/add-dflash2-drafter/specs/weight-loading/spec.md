# Spec Delta

## ADDED Requirements

### Requirement: A drafter checkpoint is checked before it loads

Every tensor the drafter's plan needs SHALL be present with the planned shape and dtype BF16. A missing tensor, a wrong
shape or dtype, or a tensor the plan does not use SHALL fail the load before any GPU work and name the tensor. Only
`.safetensors` files SHALL be opened.

#### Scenario: The Flash Next drafter
- **WHEN** `incoai/Qwen3.8-Flash-Next-DFlash2` is opened
- **THEN** all 81 tensors are matched to the plan

#### Scenario: An extra tensor
- **WHEN** a drafter checkpoint also holds its own `lm_head.weight`
- **THEN** the load fails and names `lm_head.weight`

### Requirement: The drafter uses the target's embedding and head

The drafter SHALL read the target's embedding and `lm_head` in place, in the storage form the target loaded them in. It
SHALL NOT copy either one.

#### Scenario: 12-bit head
- **WHEN** the target's `lm_head` is stored in the 12-bit form
- **THEN** the drafter's logits come from that copy, and loading the drafter adds no second head

### Requirement: Drafter memory is admitted with its weights

Loading a drafter SHALL count its weights, window cache and working buffers in the serialized memory admission before
allocating them.

#### Scenario: Not enough memory
- **WHEN** the drafter's bytes would take MemAvailable below the admission reserve
- **THEN** the load is refused before any allocation, and the message states the bytes needed and available
