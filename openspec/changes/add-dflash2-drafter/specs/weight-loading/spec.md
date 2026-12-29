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

The drafter SHALL read the target's embedding in place. It SHALL score drafts with the target's 4-bit copy of `lm_head`
where the target's plan has one (`--draft-head`), and otherwise with `lm_head` itself, in the storage form the target loaded
it in. It SHALL NOT make a copy of its own. A target whose 4-bit copy lacks a kernel for 2 to 7 rows SHALL be refused.

#### Scenario: 12-bit head
- **WHEN** the target's `lm_head` is stored in the 12-bit form
- **THEN** the drafter's logits come from that copy, and loading the drafter adds no second head

#### Scenario: 4-bit head
- **WHEN** Flash Next is planned with `--draft-head` and widths 2 to 7
- **THEN** a pass with 4 drafts launches `gemv_lm_head_draft_m4`, and reads 1,362 MB of weights in place of 1,960

#### Scenario: A missing width
- **WHEN** the target's 4-bit copy has kernels for 2 and 3 rows only
- **THEN** planning the drafter fails and names 4 rows

### Requirement: Drafter memory is admitted with its weights

Loading a drafter SHALL count its weights, window cache and working buffers in the serialized memory admission before
allocating them.

#### Scenario: Not enough memory
- **WHEN** the drafter's bytes would take MemAvailable below the admission reserve
- **THEN** the load is refused before any allocation, and the message states the bytes needed and available
