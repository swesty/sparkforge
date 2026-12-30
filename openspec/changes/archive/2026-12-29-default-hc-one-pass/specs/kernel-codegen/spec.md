# Spec delta

## MODIFIED Requirements

### Requirement: The mixer prefill kernels compute what decode computes

For 1 to T tokens, the mixer prefill kernels SHALL combine the pending block output into the streams, normalize each stream, project down, activate, project up, gate and average with decode's BF16 rounding points, but the one pass applies the norm factor after the down product. Without a pending block output the state SHALL pass through bit for bit. The final mixer has no injection matrix: it SHALL write no injection values. Nothing past the chunk's last token MAY be written in any output.

#### Scenario: First mixer
- **WHEN** a mixer has no pending block output and its state holds -0
- **THEN** the combined state has the input's bits

#### Scenario: Chunk of 100 tokens
- **WHEN** the chunk ends inside a 128-token tile
- **THEN** rows 100 and up of the state, factors, activated rows, injection and output keep their values

## REMOVED Requirements

### Requirement: The one-pass down kernel applies the norm factor after the product

**Reason**: The one pass is no longer an option but the default.
**Migration**: See "The default mixer down kernel applies the norm factor after the product".

## ADDED Requirements

### Requirement: The default mixer down kernel applies the norm factor after the product

In a plan with the one pass, `hc_prefill_combine_down` SHALL replace `hc_prefill_combine` and `hc_prefill_down`. It SHALL write the same combined state and norm factors as the combine. It SHALL multiply `bf16(c + c w)` by the down rows, `c` the combined stream and `w` the norm weight, and scale each stream's sum by that stream's factor. Every other rounding point SHALL be the down kernel's.

#### Scenario: Source of the default
- **WHEN** Flash Next's source is generated without an option
- **THEN** it has the one-pass, up and any unpack kernels, and neither the combine nor the down kernel

#### Scenario: Two runs
- **WHEN** the same chunk runs twice through the one pass
- **THEN** the outputs are bitwise equal
