## MODIFIED Requirements

### Requirement: Every generated kernel is checked or fails verification

After every check has run, `verify` SHALL add a failing row for each kernel with manifest status `generated` that no check covered, naming it and saying whether the engine loaded it. A row covers the kernel it is named for. A row named for several kernels SHALL cover only kernels whose successful launches were recorded since the previous such row, and SHALL NOT be pushed unless all of them were. A `planned` kernel SHALL NOT need a row.

#### Scenario: A check returns without a row
- **WHEN** a generated kernel's lookup fails, or its check no longer pushes a row
- **THEN** `verify` reports a failing row naming that kernel and exits non-zero

#### Scenario: Shipped plans
- **WHEN** `verify` runs on a GB10 for Flash Next, Llama 3.1 8B, and Qwen3-30B-A3B in BF16 and NVFP4
- **THEN** every generated kernel has a row and no row reports an unchecked kernel

#### Scenario: Rows named for several kernels
- **WHEN** decode attention's row (`attn_decode (split+combine)`) or a `moe layer` row is pushed after its check found and launched every kernel it names
- **THEN** the split and combine kernels, or that MoE path's kernels, count as checked

#### Scenario: A multi-kernel row is dropped
- **WHEN** decode attention's check pushes no row
- **THEN** `attn_decode_split` and `attn_decode_combine` each get a failing row

#### Scenario: Only some of a shared row's kernels are found
- **WHEN** both decode attention kernels are generated and `attn_decode_split` is found but `attn_decode_combine` is not
- **THEN** no `attn_decode (split+combine)` row is pushed, `attn_decode_combine` gets a failing row naming it, and `verify` exits non-zero

#### Scenario: A shared row's kernel is found but not launched
- **WHEN** both decode attention kernels are found and the check launches `attn_decode_split` but never launches `attn_decode_combine`, or its launch fails
- **THEN** no `attn_decode (split+combine)` row is pushed, `attn_decode_combine` gets a failing row naming it, and `verify` exits non-zero

#### Scenario: A shared row's label matches a kernel's name
- **WHEN** a shared row is labelled with a generated kernel's name that is not among the kernels it was pushed for
- **THEN** that kernel still gets a failing row unless another row covers it
