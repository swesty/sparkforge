# Spec delta

## ADDED Requirements

### Requirement: The one-pass mixer is an option of the prefill plan

The mixer prefill plan SHALL use the one-pass combine and down kernel only when asked. Without the option the plan and every generated file SHALL stay byte-identical. With it, the down tile's shared memory SHALL also hold a norm factor per token and the sums of squares they come from. Asking for it SHALL fail, naming the reason, when the plan has no mixer prefill plan or a block lacks the memory.

#### Scenario: Default
- **WHEN** Flash Next is planned without the option
- **THEN** plan.json does not name the one pass, and the combine and down kernels are generated

#### Scenario: Option on Flash Next
- **WHEN** Flash Next is planned for 16,384 prefill tokens with the option
- **THEN** the down tile needs 90,128 bytes of shared memory and nothing else in the plan changes

#### Scenario: Dense model
- **WHEN** Llama 3.1 8B is planned with the option
- **THEN** planning fails stating that the model has no HyperConnection mixers
