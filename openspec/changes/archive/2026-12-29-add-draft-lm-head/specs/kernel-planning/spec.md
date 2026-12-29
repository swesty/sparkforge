## ADDED Requirements

### Requirement: A 4-bit draft head is a plan option

`--draft-head` on `plan`, `emit` and `verify` SHALL add one NVFP4 GEMV named `lm_head_draft`, with `lm_head`'s shape and
BF16 activations, and one variant of it at each verify width. The plan of `lm_head`, its storage and every other kernel
SHALL be the ones planned without the option.

#### Scenario: Without the option
- **WHEN** any config is planned without `--draft-head`
- **THEN** the plan and the generated source are byte-identical to those from before the option existed

#### Scenario: Flash Next
- **WHEN** Flash Next is planned with `--draft-head --verify-rows 5`
- **THEN** the plan holds `lm_head_draft` (248,320 x 2,560) at one row and at width 5, `lm_head` is still in the 12-bit
  form, and every kernel planned without the option is unchanged

### Requirement: The draft head is refused where no copy can be made

The option SHALL be refused, with an error saying why, for a model with no hybrid mixer, a head that is tied to the
embedding or not BF16 in the checkpoint, and a shape that does not divide into 64 x 16 tiles.

#### Scenario: A tied head
- **WHEN** a hybrid model ties `lm_head` to the embedding and is planned with `--draft-head`
- **THEN** planning fails and says the head is tied

#### Scenario: A dense model
- **WHEN** Llama 3.1 8B is planned with `--draft-head`
- **THEN** planning fails and says the copy is planned for hybrid models only

### Requirement: The draft head counts as memory, not as decode bytes

The copy's bytes (9/16 of a byte per weight, and its global scale) SHALL count in the plan's weight memory and in the
largest context that fits. They SHALL NOT count in the bytes a plain decode step reads, and a plan note SHALL state them.

#### Scenario: Flash Next budget
- **WHEN** Flash Next is planned with `--draft-head`
- **THEN** its weight memory grows by 357.6 MB, and its decode bytes per token and tok/s ceiling do not change
