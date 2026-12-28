# Spec Delta

## ADDED Requirements

### Requirement: The GDN prefill kernel is checked against f64

`verify` SHALL run `gdn_prefill` for 1, 2, 3, 15, 16, 17 and 100 tokens on every value head, and for the planned length on at
least 8 heads (every head if it is 100 tokens or fewer), against the f64 reference. An output's error SHALL be taken over its head's largest output at that token, and
a state's over its head's largest state value; each SHALL be below 1/64. The
convolution state SHALL match bitwise. A missing kernel SHALL fail `verify`.

#### Scenario: Flash Next chunk
- **WHEN** `verify --prefill-tokens 16384` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** the `gdn_prefill` row passes and reports the largest output and state error and the length each occurred at

#### Scenario: Decorrelated keys under fast decay
- **WHEN** every length runs on q, k and v from the SiLU of a normal distribution with decays near 0.17, as well as on decode's uniform operands
- **THEN** both pass, each with its own row

#### Scenario: Values the kernel does not write
- **WHEN** the kernel skips an output row, a state element or a convolution channel, or writes the row after the chunk
- **THEN** the check fails, because every output starts as a NaN pattern that no arithmetic produces

#### Scenario: A short planned length
- **WHEN** `verify --prefill-tokens 100` or `--prefill-tokens 16` runs
- **THEN** the row reports the lengths that ran, each on every head

#### Scenario: A missing chunk kernel
- **WHEN** the plan holds a `gdn_prefill` plan but the kernel is not generated and loaded
- **THEN** `verify` fails with an error naming `gdn_prefill`

### Requirement: A long GDN prefill chunk is checked on every head

A planned length above 100 tokens SHALL also run split before its last block of 16, and every head's outputs, state and
convolution state SHALL be the whole chunk's, bit for bit.

#### Scenario: A state element skipped in long chunks only
- **WHEN** the kernel leaves one head's state unwritten in chunks of more than 100 tokens, on a head that f64 does not check
- **THEN** the row fails, although every state value is finite

### Requirement: The GDN prefill kernel's average error is checked

From 1,024 planned tokens on, the root mean square error of each head compared at the planned length SHALL be below 2.2e-3 of
its outputs and 4.5e-4 of its state.

#### Scenario: BF16 where the kernel keeps TF32
- **WHEN** the kernel rounds D, the inverse or M to BF16, or leaves `o` unrounded
- **THEN** the root mean square row fails, although the largest error stays below 1/64

### Requirement: Random GDN prefill operands stay off rounding ties

The random operands SHALL keep every convolved value away from a BF16 tie, where FP32 and f64 may round to different
neighbours and both be right.

#### Scenario: A projection on a tie
- **WHEN** a random projection convolves to a value half way between two BF16 values
- **THEN** the projection is moved by one BF16 step before the kernel or the reference reads it

### Requirement: The GDN prefill kernel is checked against decode and against itself

`verify` SHALL compare a 100-token chunk with 100 token-by-token launches of the decode kernels on the same raw projections,
outputs and state within 1/32 (each side may be 1/64 from f64) and the convolution state bitwise. It SHALL compare the chunk
split at 48 tokens with the whole one bitwise, and split at 37 tokens within 1/32. It SHALL fail if any part writes past its own last row.

#### Scenario: Lost state between chunks
- **WHEN** a kernel leaves the convolution state one token old
- **THEN** both the comparison with decode and the split comparison fail

### Requirement: The GDN prefill kernel is checked on crafted tokens

`verify` SHALL run decode's crafted 2^80 state, 2^64 q, 2^64 k and four gate cases through `gdn_prefill`, each as a one-token
chunk and as token 5 of a 16-token block, plus a full decay followed by ordinary tokens and a query nearly orthogonal to
every state row, all within 1/64 of f64. The 2^80 state SHALL sit in a different column in each row.

#### Scenario: Plain norms or gates
- **WHEN** the kernel squares q or k unscaled, sums an overflowing output norm plainly, or adds a + dt_bias in FP32
- **THEN** at least one crafted case fails

#### Scenario: Normalized keys and queries rounded to TF32
- **WHEN** q's terms cancel exactly as BF16 values to a cosine near 5e-5 with every state row, and the kernel rounds normalized instead of raw queries
- **THEN** the orthogonal case fails, where 131,072 random outputs did not show the difference

#### Scenario: State rounded to BF16
- **WHEN** the state values of the orthogonal case need more than BF16's 8 significant bits and fit TF32's 11, and the kernel rounds H0 to BF16 for its products
- **THEN** the orthogonal case fails, whatever the seed, where the largest error over random operands missed the rounding on one seed of six

#### Scenario: Unclamped decay exponents
- **WHEN** the kernel sums the decay exponents of a block without a floor
- **THEN** the full-decay case fails

### Requirement: The GDN prefill kernel's largest cancelling update is checked

`verify` SHALL run decode's cancelling update through `gdn_prefill` and require a finite state within 1/64 of the largest
value before the update.

#### Scenario: 2^24 beside 2^-4
- **WHEN** one token's update cancels a state value of 2^24, alone and inside a 16-token block
- **THEN** every state value is finite and off by less than 2^18

### Requirement: The GDN prefill kernel is timed against its memory floor

With `--bench`, `verify` SHALL time `gdn_prefill` at the planned length and report milliseconds a layer, the milliseconds of
the model's GDN layers together, and the share of the 262.6 GB/s floor reached for the bytes it reads and writes.

#### Scenario: Flash Next bench
- **WHEN** `verify --bench --prefill-tokens 16384` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** the `gdn_prefill` row reports its time beside a 2.85 ms floor and the total for 36 layers
