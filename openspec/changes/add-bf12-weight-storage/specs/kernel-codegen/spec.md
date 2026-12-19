# Spec Delta

## ADDED Requirements

### Requirement: The 12-bit BF16 GEMV gives the BF16 GEMV's bits

For a linear stored in the 12-bit form, the generated decode GEMV SHALL rebuild each weight's exact BF16 bits from
its packed byte, its exponent code and the row's base, take an escaped weight's bits from the escape table, and
accumulate in the same lane ownership and order as the BF16 GEMV of the same shape. Its outputs SHALL be bitwise
equal to that GEMV's on the unpacked weights.

#### Scenario: Bitwise equal outputs
- **WHEN** the 12-bit GEMV and the BF16 GEMV run on the same weights and activation
- **THEN** every output row has the same 16 bits

#### Scenario: Escaped weights
- **WHEN** a row has weights outside its exponent window, including in its first and last columns
- **THEN** the output still equals the BF16 GEMV's bit for bit

#### Scenario: Row widths
- **WHEN** K is 2,560 (two and a half groups of 1,024 columns)
- **THEN** the kernel reads the partial group and its outputs are bitwise equal

### Requirement: A packed linear never reaches the BF16 GEMV

A linear whose weights are stored in the 12-bit form SHALL get the 12-bit GEMV or no generated kernel. A shape the
12-bit GEMV does not support SHALL be refused when the plan is made, not at launch.

#### Scenario: Unsupported width
- **WHEN** `bf12` storage is requested and an eligible linear's K is not a multiple of 512
- **THEN** planning fails, naming the linear and its K

#### Scenario: The manifest names the packed kernel's inputs
- **WHEN** code is generated for a plan with a packed `lm_head`
- **THEN** `gemv_lm_head` takes the packed rows, the row table and the escape table, and the source holds no BF16 GEMV for that linear
