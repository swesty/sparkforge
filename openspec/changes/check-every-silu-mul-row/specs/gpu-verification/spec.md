## RENAMED Requirements

- FROM: `### Requirement: The silu_mul check launches the rows it has buffers for`
- TO: `### Requirement: The silu_mul check covers every row of its grid`

## MODIFIED Requirements

### Requirement: The silu_mul check covers every row of its grid

`verify` SHALL launch `silu_mul` on the manifest's grid, with input and output buffers of exactly that many rows, at the
width the kernel was generated for. Each row SHALL have its own input and SHALL be compared with the f64 reference
against its own largest value. It SHALL check the first row launched alone the same way, into its own zeroed output.
With `--bench` it SHALL time that one-row launch and count one row's bytes.

#### Scenario: Flash Next at 16,384 prefill tokens
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next, whose `silu_mul` grid has one block row per token
- **THEN** the check reads and writes only its 16,384-row buffers, compares every row and passes

#### Scenario: Flash Next at 32,768 prefill tokens
- **WHEN** `verify --prefill-tokens 32768` runs for Flash Next, whose `silu_mul` grid has one block row per token
- **THEN** all 32,768 rows are compared and the check passes

#### Scenario: Only the last row is wrong
- **WHEN** a `silu_mul` that gets only the last row of the grid wrong is checked
- **THEN** the check fails and names that row

#### Scenario: Only the one-row launch is wrong
- **WHEN** a `silu_mul` that writes nothing when its grid has one row is checked for a plan whose grid has 2,048 rows
- **THEN** the check fails

#### Scenario: Shared expert of another width
- **WHEN** the prefill layer generates `silu_mul` at a shared expert's width of 1,280 and the routed experts' is 640
- **THEN** the check uses rows of 1,280
