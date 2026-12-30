# Spec delta

## MODIFIED Requirements

### Requirement: Mixer prefill checks cover lost small squares and exact buffers

`verify` SHALL run the plan's mixer version, as a first, a combining and a final mixer, on states that hold 16 at elements 0, 8, 16 and 24 of every stream and 1/256 elsewhere. It SHALL do so for one token and for one token more than a down block owns, with input and output buffers of exactly those rows, and hold every stage to the limits of the other mixer checks.

#### Scenario: Squares added one by one
- **WHEN** a kernel adds a thread's 640 squares to one running f32 sum
- **THEN** its norm factor is off by about 1.9e-5 on the first mixer's state, and its row fails

#### Scenario: Both versions
- **WHEN** `verify` runs for Flash Next with and without `--hc-exact`
- **THEN** the rows for 1 and 129 tokens pass

## REMOVED Requirements

### Requirement: Verify checks the mixer version the plan has

**Reason**: The one pass is no longer an option but the default.
**Migration**: See "Verify checks the mixer version of its plan".

## ADDED Requirements

### Requirement: Verify checks the mixer version of its plan

For a plan with the one pass, `verify` SHALL run the mixer's length, padding, split and decode comparisons on `hc_prefill_combine_down` and the up kernel, with an f64 reference that applies the norm factor where that kernel does. With `--bench` it SHALL time the one-pass kernel in place of the combine and the down kernel. With `--hc-exact` it SHALL check and time the exact kernels.

#### Scenario: Flash Next at 16K
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next on a GB10
- **THEN** every mixer row passes, and a time is printed for the one-pass kernel, the up kernel, one mixer and 96 mixers
