# Spec Delta: gpu-verification

## ADDED Requirements

### Requirement: Mixer prefill kernels are checked against f64

`verify` SHALL check each mixer prefill kernel at 1, 100, 127, 128, 129 and the planned number of tokens, for a first mixer (no pending block output), a combining mixer and a final mixer (no injection matrix), each kernel from the device's output of the kernel before it. The combined state and the factors SHALL be checked in full. The two products SHALL be checked on sampled tokens in full and on sampled columns for every token.

#### Scenario: Flash Next at 16K
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next on a GB10
- **THEN** every mixer prefill kernel passes at every length

#### Scenario: One stream's partial sum dropped
- **WHEN** the down kernel adds three of the four streams' partial sums
- **THEN** its row fails

#### Scenario: 12-bit down weights
- **WHEN** the plan stores the down weights in 12 bits
- **THEN** the unpacked weights are compared bitwise with the originals, and the mixer checks read the unpacked weights

### Requirement: Mixer prefill checks catch writes past the chunk

Every output and scratch buffer SHALL hold a poison value before a check and extend past what the call may use. After each call, including the first part of a split chunk, a changed value outside the call's own rows SHALL fail its kernel's row.

#### Scenario: Padded rows written
- **WHEN** a kernel also writes the rows that pad a 100-token chunk to a whole tile
- **THEN** its row fails

### Requirement: A split mixer chunk equals the whole chunk

`verify` SHALL run one chunk whole and in two parts, and require the same state, activated rows, injection and output bitwise. Both parts SHALL hold at least one token. It SHALL also run the decode kernels token by token over 100 tokens, or the planned tokens if fewer, and require the chunk to agree within tolerance.

#### Scenario: Split inside a tile
- **WHEN** 100 tokens are split after 37
- **THEN** the two parts' outputs equal the whole chunk's

#### Scenario: Plan of two tokens
- **WHEN** `verify` runs for a plan of two prefill tokens
- **THEN** the chunk is split after the first token

### Requirement: Mixer prefill kernels are timed alone and as a mixer

With `--bench`, `verify` SHALL time each mixer prefill kernel and the whole mixer at the planned tokens, each on an idle stream after an L2 eviction, and report the median, the spread, the products' TFLOP/s and the time of all the model's per-layer mixers together.

#### Scenario: Flash Next at 16,384 tokens
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next
- **THEN** it prints a time for each kernel, for one mixer and for 96 mixers
