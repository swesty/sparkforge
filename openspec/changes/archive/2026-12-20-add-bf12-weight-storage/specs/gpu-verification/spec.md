# Spec Delta

## ADDED Requirements

### Requirement: The 12-bit GEMV is checked bitwise against the BF16 GEMV

`verify` SHALL run the 12-bit GEMV and the BF16 GEMV of the same shape on the same weights and require bitwise-equal
outputs, as well as the usual f64 reference tolerance. The weights SHALL include rows with escapes: an escape in
the first column, one in the last column, zeros and subnormals, and a row at the per-row limit whose escapes
include normal values large enough that a wrong or missing entry changes the row's output.

#### Scenario: Equal
- **WHEN** `verify` runs on a plan with a packed linear
- **THEN** its row passes only if every output's bits equal the BF16 GEMV's

#### Scenario: A wrong exponent base
- **WHEN** one row's base in the row table is off by one
- **THEN** the row fails

#### Scenario: A wrong escape value
- **WHEN** the last normal-valued escape of the row at the per-row limit has its sign flipped in the escape table
- **THEN** the row fails

### Requirement: The check's escapes fit the matrix it runs on

A matrix whose escape table is smaller than the check's escapes together SHALL get as many of them as its table
holds: the corner escapes first, then the limit row with what is left (none in a matrix of fewer than three rows).
The result row SHALL report how many escapes it ran with.

#### Scenario: A matrix too small for the full escape set
- **WHEN** `verify` runs on a packed linear of 32 rows by 512 columns (32 escape entries)
- **THEN** its weights pack, with the four corner escapes and 28 in the limit row, and the row says so

### Requirement: The 12-bit GEMV is timed against the BF16 GEMV on the same weights

Under `--bench`, `verify` SHALL time the 12-bit GEMV and the BF16 GEMV of the same shape in one run, with weights
that do not stay in L2 between launches, and report each kernel's time, its bandwidth on its own bytes and the
time ratio.

#### Scenario: Bench row
- **WHEN** `verify --bench` runs on a plan with a packed `lm_head`
- **THEN** it prints the packed kernel's microseconds and GB/s on its packed bytes, and the BF16 kernel's on its bytes, from the same run
