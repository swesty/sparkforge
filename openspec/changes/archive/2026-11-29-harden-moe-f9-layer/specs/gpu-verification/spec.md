## MODIFIED Requirements

### Requirement: The F9 layer is checked per slot group, routed alone, and on repeat

For a `MixedFused` layer `verify` SHALL score the routed and shared activations separately and check the output twice: as run, and from a down launch with a zero gate in its own `sg` buffer (the routed sum alone, for any x). Counters SHALL be 0 after every launch, and a repeat launch over sentinels SHALL be bitwise equal. With `--bench`, the output SHALL be set to sentinels before timing; afterwards it SHALL match and the counters SHALL be 0.

#### Scenario: F9 mutations are caught
- **WHEN** either F9 kernel skips its counter reset, swaps gate and up (routed or shared), drops a split from its reduce, ignores the routing weights or the shared gate, or drops the shared rows
- **THEN** `verify` fails

#### Scenario: Low-energy input
- **WHEN** the layer's input is scaled by 1/256, so x · (-x) is too small to drive a sigmoid to 0
- **THEN** the routed-only check still passes on a correct layer

## ADDED Requirements

### Requirement: The F9 layer's tails are checked against f64

For a `MixedFused` layer `verify` SHALL run both F9 kernels on fixtures with stated sums: gate -96 and up 2^20 in every slot's row 0 (routed and shared), and a shared down row of 2^128 with gate 0.5 and zero routed activations. Every such activation SHALL be within 1/256 of f64 and nonzero, out[0] SHALL be BF16 2^127 and every other output 0.

#### Scenario: Tail mutations are caught
- **WHEN** the routed epilogue's f64 redo is removed, or the shared down row is stored as f32
- **THEN** `verify` fails, reporting the lost SiLU tail or the lost shared-row range
