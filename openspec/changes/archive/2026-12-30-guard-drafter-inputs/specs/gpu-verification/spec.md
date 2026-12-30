## MODIFIED Requirements

### Requirement: Drafter kernels are checked against f64

`verify --drafter <config>` SHALL check every generated drafter kernel at every planned block size against an f64
reference, within 1/64. Each kernel SHALL be fed the device output of the kernel before it. Output past the rows asked
for SHALL be checked to be unwritten, and `verify` SHALL confirm that a selector writing one draft too many fails. The cases SHALL use only positions and context
lengths that the plan has.

#### Scenario: All block sizes
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --drafter configs/qwen3.8-flash-next-dflash2.json` runs on a GB10
- **THEN** each drafter kernel has a passing row for every block size from 2 to 8

#### Scenario: A kernel with no check
- **WHEN** a drafter kernel is generated and no check covers it
- **THEN** `verify` fails and names the kernel

#### Scenario: The shortest window
- **WHEN** the supplied drafter config is checked with `sliding_window` 8
- **THEN** no context is longer than 8 positions, and every kernel passes

#### Scenario: The mask is the last token
- **WHEN** the supplied drafter config is checked with `mask_token_id` 248319
- **THEN** the anchor is another token, and every kernel passes

### Requirement: Drafter attention is checked at its edges

The drafter's attention check SHALL cover an empty context, a context shorter than the window, one that wraps the cache,
and the first position each row may read. Keys and values outside a row's window SHALL hold NaN in the check.

#### Scenario: A key read from outside the window
- **WHEN** the kernel reads a key at the position just below a row's window
- **THEN** that row's output is NaN and the check fails

#### Scenario: A value only the first row sees
- **WHEN** the keys and values at the first row's lowest position are NaN
- **THEN** the other rows still match the reference, at every block size

### Requirement: Candidate selection is checked on ties

The top-16 and selector checks SHALL compare token ids exactly with a host reference, including rows with tied logits at
the cutoff, tied selector scores, and candidates at the first and last token id.
Each draft SHALL be a candidate of its row whose score, after the draft the kernel chose before it, is the best or within
f32 rounding of it. Exactly equal scores SHALL give the lowest token id.

#### Scenario: All logits equal
- **WHEN** every logit in a row is equal
- **THEN** the candidates are token ids 0 to 15

#### Scenario: Two close scores and a distant one
- **WHEN** a row's two best scores are 0.00005 apart and the selector returns the third candidate, or no candidate
- **THEN** the check fails

### Requirement: The drafter matches its reference implementation

`verify-weights` with a drafter SHALL run the real checkpoint on recorded inputs and compare with outputs recorded from
the reference implementation. Fed the recorded input of each stage, each layer's output SHALL be within 1/16 of the
recorded one, and a row's 16 candidates SHALL be distinct tokens that differ from the recorded ones only by tokens tied
at the cutoff. The logits of the candidates both hold SHALL differ by at most 1/128 of the row's largest.

#### Scenario: Wrong rotary layout
- **WHEN** the rotary embedding pairs elements in the interleaved layout instead of the reference's
- **THEN** the first layer's comparison fails

#### Scenario: A recording the drafter cannot run
- **WHEN** a recorded block has too many rows, positions outside the model's range, a token outside the vocabulary, or a context
  that does not fill the window before it
- **THEN** the command fails and names that block before the drafter reads the value

#### Scenario: A head wrong by a constant factor
- **WHEN** every candidate's logit is twice the recorded one and the candidates are the same
- **THEN** the comparison fails

## ADDED Requirements

### Requirement: Drafter passes are checked with bad device values

`verify --drafter` SHALL run whole passes with the device's anchor at -1 and at the vocabulary's size, and with its
position near both ends of a 32-bit integer and one past the last that fits. A bad anchor's pass SHALL match the reference
with a row of zeros, and SHALL leave the same bits whatever lies beside the tables. A bad position's pass SHALL
leave the cache and attention's split outputs unwritten.

#### Scenario: An unchecked anchor
- **WHEN** a kernel reads the table row before the first or after the last
- **THEN** the check fails

#### Scenario: A position that would overflow
- **WHEN** a 5-row pass finds position 2147483642 on the device
- **THEN** the pass finishes, and the cache and attention's split outputs are unchanged
