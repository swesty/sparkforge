## MODIFIED Requirements

### Requirement: The F9 epilogues keep finite tails and the shared row's range

SiLU·up in both F9 gate/up epilogues SHALL use the stable form: e = exp(-|g|), then g/(1+e)·u for g ≥ 0 and g·e/(1+e)·u for g < 0. A routed f32 result that is NaN or below the f32 normal range, for g < 0 and u ≠ 0, SHALL be redone in f64. The shared activation SHALL be computed in f64 from the f64 gate/up sums, never narrowed. The shared down rows SHALL stay f64 in the workspace, and be gated and added to the routed sum in f64, rounded once to BF16.

#### Scenario: Stated tails
- **WHEN** a slot's gate sum is -96 and its up sum 2^20, or the shared down row sums to 2^128 with gate 0.5 and every routed activation 0
- **THEN** the activation is about -2.0e-34 (f64 within 1/256, not -0), and the output is the finite BF16 2^127

#### Scenario: Tiny shared operand
- **WHEN** the shared gate and up sums are 2^-150 and 2^90, or 2^80 and 2^-151
- **THEN** the shared activation is BF16 2^-61, or 2^-71

#### Scenario: Close cancellation
- **WHEN** the routed sum is -0.5 and the shared row 1 + 2^-25, or -1 and 2 + 2^-24, with gate 0.5
- **THEN** the output is BF16 2^-26, or 2^-25

## ADDED Requirements

### Requirement: A zero shared gate gives the routed sum alone

When the shared gate is 0, the F9 down combine SHALL write the BF16-rounded routed sum without reading the shared row. Its arrivals and counter resets SHALL be unchanged.

#### Scenario: Infinite shared row
- **WHEN** the shared activation is infinite, so every shared down row is inf or NaN, and the gate is 0
- **THEN** each output is the BF16 routed sum
