# Spec delta

## REMOVED Requirements

### Requirement: The one-pass mixer is an option of the prefill plan

**Reason**: The one pass passed its accuracy rule and is the default.
**Migration**: Drop `--hc-one-pass`. Use `--hc-exact` for the former default.

## ADDED Requirements

### Requirement: The one-pass mixer is the prefill plan's default

The mixer prefill plan SHALL use the one-pass combine and down kernel when a block has the shared memory for it: the down tile's, plus a norm factor per token and the sums of squares they come from. Otherwise it SHALL use the exact combine and down kernels and carry a note with the bytes needed. With `--hc-exact` it SHALL use the exact kernels, and nothing else in the plan SHALL change. That option SHALL fail, naming the reason, when the plan has no mixer prefill plan.

#### Scenario: Default
- **WHEN** Flash Next is planned for 16,384 prefill tokens on GB10
- **THEN** plan.json names the one pass, and its down tile needs 90,128 bytes of shared memory

#### Scenario: Exact option
- **WHEN** Flash Next is planned with `--hc-exact`
- **THEN** the combine and down kernels are generated, and the down tile needs 87,568 bytes

#### Scenario: Block too small for the one pass
- **WHEN** a target's blocks have 87,568 bytes of shared memory
- **THEN** the plan holds the exact kernels and a note says that `hc_prefill_combine_down` needs 90,128 bytes

#### Scenario: Dense model
- **WHEN** Llama 3.1 8B is planned with `--hc-exact`
- **THEN** planning fails stating that the model has no HyperConnection mixers
