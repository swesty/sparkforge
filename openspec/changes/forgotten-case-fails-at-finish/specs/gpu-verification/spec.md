## MODIFIED Requirements

### Requirement: Every generated kernel is checked or fails verification

After all checks run, `verify` SHALL add a failing row for each kernel with manifest status `generated` that no check covered, naming it and saying whether the engine loaded it. A one-kernel row covers the kernel it is named for. A row for several kernels SHALL be pushed only by its case, once the case recorded a successful launch of each kernel's own function, and covers only those kernels. A case that does not push its row SHALL fail every kernel it names. A `planned` kernel needs no row.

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
- **WHEN** both decode attention kernels are found and the check launches `attn_decode_split` but never launches `attn_decode_combine`
- **THEN** no `attn_decode (split+combine)` row is pushed, `attn_decode_combine` gets a failing row saying it had no recorded launch, `attn_decode_split` gets one saying the row was not pushed, and `verify` exits non-zero

#### Scenario: A later case of a shared row lacks a launch
- **WHEN** one decode attention case launches both kernels and pushes its row, and a later case launches only `attn_decode_split`
- **THEN** the later case's row is not pushed, `attn_decode_split` and `attn_decode_combine` each get a failing row for that case although the earlier row covered them, and `verify` exits non-zero

#### Scenario: A case ends without its row
- **WHEN** one decode attention case pushes its row, and a later case launches only `attn_decode_split` and ends (for example by `continue`) without pushing its row
- **THEN** `attn_decode_split` and `attn_decode_combine` each get a failing row naming the later case although the earlier row covered them, and `verify` exits non-zero

#### Scenario: A case's launches end with it
- **WHEN** one decode attention case launches both kernels and ends without its row, and the next case launches only `attn_decode_split`
- **THEN** the next case's row is not pushed and `attn_decode_split` and `attn_decode_combine` each get a failing row for that case

#### Scenario: Shared-row cases do not nest
- **WHEN** a check opens a shared-row case while another is still open
- **THEN** `verify` stops with a panic saying cases do not nest

#### Scenario: Rows are finished with a case open
- **WHEN** code finishes `verify`'s rows while a shared-row case is still open
- **THEN** it does not compile: the open case borrows the rows that finishing consumes

#### Scenario: A case is forgotten instead of dropped
- **WHEN** one decode attention case pushes its row, and a later case launches only `attn_decode_split` and is passed to `std::mem::forget`
- **THEN** finishing the rows stops with a panic instead of returning a table where the earlier row covers both kernels

#### Scenario: A launch's closure opens or ends a case
- **WHEN** a launch starts outside any case, or its closure opens a case or ends one before returning
- **THEN** the launch counts for no case, so a case that needed it gets failing rows

#### Scenario: A launch closure returns Ok without launching
- **WHEN** a launch closure returns `Ok` without launching the function it was given
- **THEN** the launch is still recorded: `verify` trusts its own launch closures, each of which builds its launch from that function

#### Scenario: Cases, launches and rows are one accumulator
- **WHEN** one decode attention case pushes its row and a later case ends without its row
- **THEN** the table `verify` returns has the later case's failing rows, since there is no second launch log for them to be queued on

#### Scenario: A launch is recorded under the function that ran
- **WHEN** a check launches the function the engine loaded for `attn_decode_split`
- **THEN** only `attn_decode_split` counts as launched: the launch takes its entry and function from one lookup, and no caller names the kernel

#### Scenario: A shared row's launch returns an error
- **WHEN** the launch of a kernel a shared row covers returns an error
- **THEN** `verify` stops with an error naming that kernel and exits non-zero

#### Scenario: A shared row's label matches a kernel's name
- **WHEN** a shared row is labelled with a generated kernel's name that is not among the kernels it was pushed for
- **THEN** that kernel still gets a failing row unless another row covers it
