# Spec Delta

## ADDED Requirements

### Requirement: The 12-bit HyperConnection down kernel gives the BF16 kernel's bits

For a down linear stored in the 12-bit form, the generated down kernel SHALL rebuild each weight's exact BF16 bits
in registers (an escaped weight from the escape table) and combine, normalize and project with the BF16 down
kernel's arithmetic in its order. The combined state, the normalized streams and the down rows SHALL be bitwise
equal to the BF16 down kernel's on the unpacked weights.

#### Scenario: Bitwise equal outputs
- **WHEN** the 12-bit and the BF16 down kernels run on the same weights, state, block output and injection
- **THEN** the combined state, the normalized streams and every down row have the same bits

#### Scenario: Injection rows
- **WHEN** the kernel runs the rows past the low rank
- **THEN** they are read from the injection matrix's packed rows with that matrix's row table and escapes, and are bitwise equal

#### Scenario: Escaped weights
- **WHEN** a row has weights outside its exponent window, including in the first and last columns of a stream
- **THEN** the row still equals the BF16 kernel's bit for bit

### Requirement: The 12-bit down kernel takes both matrices' packed buffers and loads before its wait

The 12-bit down kernel SHALL take the packed rows, the row table and the escape table of the down matrix and of
the injection matrix (the injection three null for the final mixer) in place of `W_down` and `W_inject`, followed
by the BF16 kernel's other arguments. Each thread SHALL load its packed bytes of the row, and the row's base,
before the dependency wait.

#### Scenario: The weights are requested before the wait
- **WHEN** the kernel is generated
- **THEN** its packed-row loads and its base load come before `pdl_entry()`, and nothing the step writes is read before it

#### Scenario: The final mixer
- **WHEN** `gemv_hc_down_final` is bound
- **THEN** its three injection arguments are null and its 320 rows read the down matrix alone

### Requirement: A packed down linear never reaches the BF16 down kernel

A down linear whose weights are stored in the 12-bit form SHALL get the 12-bit down kernel or no generated kernel.

#### Scenario: The manifest names the packed kernel's inputs
- **WHEN** code is generated for a plan with packed down linears
- **THEN** `gemv_hc_down_inject` and `gemv_hc_down_final` take the packed rows, row table and escape table of both matrices, the source holds no BF16 down kernel, and `gemv_hc_up` is unchanged
