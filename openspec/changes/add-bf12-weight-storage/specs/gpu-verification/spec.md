# Spec Delta

## ADDED Requirements

### Requirement: The 12-bit GEMV is checked bitwise against the BF16 GEMV

`verify` SHALL run the 12-bit GEMV and the BF16 GEMV of the same shape on the same weights and require bitwise-equal
outputs, as well as the usual f64 reference tolerance. The weights SHALL include rows with escapes: an escape in
the first column, one in the last column, a row at the per-row limit, and zeros and subnormals.

#### Scenario: Equal
- **WHEN** `verify` runs on a plan with a packed linear
- **THEN** its row passes only if every output's bits equal the BF16 GEMV's

#### Scenario: A wrong exponent base
- **WHEN** one row's base in the row table is off by one
- **THEN** the row fails

### Requirement: The 12-bit GEMV is timed against the BF16 GEMV on the same weights

Under `--bench`, `verify` SHALL time the 12-bit GEMV and the BF16 GEMV of the same shape in one run, with weights
that do not stay in L2 between launches, and report each kernel's time, its bandwidth on its own bytes and the
time ratio.

#### Scenario: Bench row
- **WHEN** `verify --bench` runs on a plan with a packed `lm_head`
- **THEN** it prints the packed kernel's microseconds and GB/s on its packed bytes, and the BF16 kernel's on its bytes, from the same run
