# Spec Delta

## ADDED Requirements

### Requirement: A stationary down block reads its activations once per N group

Where the plan makes `down` stationary, a `gemm_moe_down_fp4` block (both modes) SHALL read each of its rows' activations from global memory once per launch, whatever the number of N-tiles in the group. Its results SHALL meet the same tolerances and bounds as the streaming form's, and blocks whose 64 rows lie past the end of a ragged M-tile SHALL exit without writing.

#### Scenario: Flash Next's source
- **WHEN** Flash Next's source is generated
- **THEN** the copies of the rows' activations come before the walk over the group's N-tiles, and the walk loads only weights and their scales

#### Scenario: Ragged M-tile
- **WHEN** an expert has 37 rows in a 128-row M-tile
- **THEN** the first block writes 37 rows' outputs, and the second writes nothing

#### Scenario: Inkling's source
- **WHEN** Inkling 2 mini's source is generated
- **THEN** its `down` gathers its rows for each k-block, one N-tile a block

## MODIFIED Requirements

### Requirement: A grouped launch runs only kernels generated for its plan

The host call SHALL fail before launching unless the engine's compiled source holds the grouped kernels generated for the launch's plan: plans of one model at two chunk sizes share kernel names but not their N group or tile bound.

#### Scenario: Engine built for another chunk size
- **WHEN** an engine compiled for 4,096 tokens (N group 5) is launched with the 8,192-token plan (N group 4)
- **THEN** the launch fails before any GPU work, naming the plan the kernels were not generated for
