# Spec Delta

## ADDED Requirements

### Requirement: The 12-bit down kernel is checked bitwise against the BF16 down kernel

For a plan with packed down linears, `verify` SHALL run each down kernel's existing checks (the f64 `GatedResidual`
reference with and without a pending combine, and the replay) on weights packed by the loader's packer, and SHALL
also run the BF16 down kernel of the same shape on the unpacked weights and require the combined state, the
normalized streams and the down rows to be bitwise equal for every input.

#### Scenario: Equal
- **WHEN** `verify` runs on a plan with packed down linears
- **THEN** each down kernel's row passes only if every output's bits equal the BF16 down kernel's

### Requirement: The down check's weights hold the escapes that can go wrong

The weights of the 12-bit down check SHALL include escapes in the first and last columns of a stream, in a down row
and in an injection row, and a row at the per-row limit that holds normal values large enough to change the row. In
each matrix, an escape at the first column of a stream after the first SHALL be a nonzero normal value large enough to
change its row, so that a decoder reading zero in its place fails.

#### Scenario: Planted escapes
- **WHEN** the check packs its weights for Flash Next's down kernels
- **THEN** the down matrix and the injection matrix each hold an escape in a first and a last stream column, and one down row holds 64 escapes

#### Scenario: A wrong exponent base
- **WHEN** one row's base in a row table is off by one
- **THEN** the row fails

#### Scenario: A wrong escape value
- **WHEN** the last normal-valued escape of the row at the per-row limit has its sign flipped
- **THEN** the row fails

#### Scenario: A zeroed stream-boundary escape
- **WHEN** the value of a nonzero escape at a stream's first column is replaced by zero, in the down matrix or in the injection matrix
- **THEN** that row's output changes and no other output does, and the check reports it caught

### Requirement: The 12-bit down kernel is timed beside the BF16 down kernel

Under `--bench`, `verify` SHALL time the 12-bit down kernel as it times the BF16 one (rotated copies of the packed
rows, plain and PDL-chained rows, and the `hc_mixer` row), and SHALL time the BF16 down kernel of the same shape in
the same run in the same mode for each of those rows (plain, PDL-chained when the plan without 12-bit storage chains
it, and the whole mixer with the BF16 down kernel) and report its time and the ratio on that row.

#### Scenario: Bench rows
- **WHEN** `verify --bench` runs on a plan with packed down linears
- **THEN** `gemv_hc_down_inject`, its PDL-chained row, `hc_mixer` and its PDL-chained row report the 12-bit kernel's times with bandwidth on its packed bytes, and each row also reports the BF16 kernel's (or BF16 mixer's) time in the same mode from the same run and the time ratio

### Requirement: The 12-bit down kernel is also timed without escapes

Under `--bench`, each 12-bit down kernel's row SHALL also report the kernel's time on zeroed packed rows and tables
(the escape-free workload the `hc_mixer` row times), plain and PDL-chained, with its ratio to the BF16 kernel.

#### Scenario: Escape-free rows
- **WHEN** `verify --bench` runs on a plan with packed down linears
- **THEN** `gemv_hc_down_inject` and its PDL-chained row each report an escape-free 12-bit time and its ratio to the BF16 kernel's time in the same mode
