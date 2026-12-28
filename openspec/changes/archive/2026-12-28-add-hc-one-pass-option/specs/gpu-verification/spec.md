# Spec delta

## ADDED Requirements

### Requirement: Mixer norm factors are held to an f32 limit

`verify` SHALL fail a mixer prefill kernel whose norm factors differ from f64 factors of the device's combined state by more than 1e-5, relative to the token's largest factor. The limit for BF16 outputs SHALL NOT apply to them.

#### Scenario: Squares taken after the norm weights
- **WHEN** a kernel sums the squares of the values it has already multiplied by the norm weights
- **THEN** its row fails

### Requirement: Verify checks the mixer version the plan has

With the one-pass option, `verify` SHALL run the mixer's length, padding, split and decode comparisons on `hc_prefill_combine_down` and the up kernel, with an f64 reference that applies the norm factor where that kernel does. With `--bench` it SHALL time the one-pass kernel in place of the combine and the down kernel.

#### Scenario: Flash Next at 16K with the option
- **WHEN** `verify --bench --prefill-tokens 16384 --hc-one-pass` runs for Flash Next on a GB10
- **THEN** every mixer row passes, and a time is printed for the one-pass kernel, the up kernel, one mixer and 96 mixers
