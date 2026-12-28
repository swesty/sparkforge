# Spec delta

## ADDED Requirements

### Requirement: The one-pass down kernel applies the norm factor after the product

With the one-pass option, `hc_prefill_combine_down` SHALL replace `hc_prefill_combine` and `hc_prefill_down`. It SHALL write the same combined state and norm factors as the combine. It SHALL multiply `bf16(c + c w)` by the down rows, `c` the combined stream and `w` the norm weight, and scale each stream's sum by that stream's factor. Every other rounding point SHALL be the down kernel's.

#### Scenario: Source with the option
- **WHEN** the source is generated with the option
- **THEN** it has the one-pass, up and any unpack kernels, and neither the combine nor the down kernel

#### Scenario: Two runs
- **WHEN** the same chunk runs twice through the one pass
- **THEN** the outputs are bitwise equal
