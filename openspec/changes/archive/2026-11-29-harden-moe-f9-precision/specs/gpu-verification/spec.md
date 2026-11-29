## MODIFIED Requirements

### Requirement: The F9 layer's tails are checked against f64

For a `MixedFused` layer `verify` SHALL run both F9 kernels on fixtures with stated sums. The routed fixtures SHALL hold one expert, read by every slot, so no second full-size bank is placed. Each stated activation and output SHALL match f64: within 1/256 and nonzero for the SiLU tail, bitwise for the others, and every other output row 0.

#### Scenario: Stated fixtures
- **WHEN** `verify` runs a `MixedFused` layer
- **THEN** it checks silu(-96) × 2^20 in every slot and the shared expert, shared silu 2^-61 and 2^-71, 0.5 × 2^128 → BF16 2^127, the residuals 2^-26 and 2^-25, and a zero gate over an infinite shared row giving the routed sums

#### Scenario: Tail mutations are caught
- **WHEN** the routed epilogue's f64 redo is removed, the shared down row is stored as f32, the shared epilogue narrows its sums to f32, the combine adds in f32, or the combine multiplies a zero gate by the shared row
- **THEN** `verify` fails, naming the lost tail, range, operand, precision or zero gate

#### Scenario: One bank
- **WHEN** the tail fixtures are placed
- **THEN** they allocate one routed expert of gate/up and of down, besides the shared expert's copies, while the layer's bank is still allocated

## ADDED Requirements

### Requirement: The routed-only check writes over sentinels

Before the routed-only down launch, `verify` SHALL set the output to sentinels, and SHALL fail when any output still holds one afterwards.

#### Scenario: Silent zero-gate launch
- **WHEN** the down kernel returns without writing for a zero gate, and the input is all zero, so the earlier output equals the routed reference
- **THEN** `verify` fails, reporting the routed-only output not written
