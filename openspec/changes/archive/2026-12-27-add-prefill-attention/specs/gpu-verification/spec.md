# Spec Delta: gpu-verification

## ADDED Requirements

### Requirement: QSA prefill kernels are checked against f64

`verify` SHALL check each QSA prefill kernel at 1, 3, 4, 5, 100 and the planned number of tokens, from position 0 and from a position inside a group with more groups before it than a token selects (or as late as the model's positions leave room for the chunk), each kernel from the device's output of the kernel before it.

#### Scenario: Flash Next at 16K
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next on a GB10
- **THEN** every QSA prefill kernel passes at every length

#### Scenario: Chunk as long as the model's positions
- **WHEN** the planned tokens equal the model's positions
- **THEN** the checks run from position 0 and none is refused for passing the positions

#### Scenario: Future token read
- **WHEN** the attention lets a token read the position after its own
- **THEN** its row fails

### Requirement: QSA prefill checks cover every cache value and sampled tokens

The caches, index queries and rotary table SHALL be checked for every token. The selection and the attention SHALL be checked on sampled tokens that include whole blocks at both ends. A selected group MAY differ from the f64 choice only when its score is within f32 rounding of the last kept score.

#### Scenario: Near tie
- **WHEN** two groups' scores at the last place differ by less than f32 rounding and the device keeps the other one
- **THEN** the row passes and reports the token as a near tie

### Requirement: QSA prefill selection is checked on exact ties

`verify` SHALL also run the selection on small integer keys and queries, whose scores collide exactly, with one NaN key, from position 0 and at the last positions the caches hold, and SHALL accept only the reference's groups.

#### Scenario: Tie resolved one id off
- **WHEN** the selection drops the last group kept at a tied score
- **THEN** the exact-tie row fails

### Requirement: QSA prefill attention is checked with NaN values

`verify` SHALL put NaN bytes in V at positions that only some of a block's tokens selected and at the last token's own position, and SHALL require NaN exactly in the outputs that read them and the unchanged run's bits everywhere else.

#### Scenario: NaN reaches a neighbour
- **WHEN** the attention lets a NaN reach a token of the block that did not select its position
- **THEN** its row fails

### Requirement: QSA prefill checks catch writes past the chunk

Every cache, scratch and output buffer, the raw key ring included, SHALL hold NaN bytes before a check, except the cache contents before the chunk, and SHALL extend past what the call may use. A changed value outside the call's own SHALL fail its kernel's row.

#### Scenario: Raw key ring not written
- **WHEN** the prep leaves the ring as it was
- **THEN** its row fails

#### Scenario: Write past the raw key ring
- **WHEN** the prep writes a slot after the ring's last
- **THEN** its row fails

### Requirement: A split QSA chunk equals the whole chunk

`verify` SHALL run one chunk twice and in two parts and require bitwise equal caches. The output SHALL be bitwise equal too, except that after a cut inside a block of 4 tokens it SHALL agree within tolerance. `verify` SHALL also run the decode kernels token by token over 100 tokens, or the planned tokens if fewer, and require bitwise equal caches and an output within tolerance.

#### Scenario: Split inside a group
- **WHEN** 100 tokens are split after the first, the sixth and the 99th
- **THEN** the caches equal the whole chunk's bitwise

### Requirement: QSA prefill kernels are timed alone and as a stage

With `--bench`, `verify` SHALL time each QSA prefill kernel and the whole stage at the planned tokens from position 0, each on an idle stream after an L2 eviction, and report the median, the spread, the groups read per token and the time of all the model's QSA layers together.

#### Scenario: Flash Next at 16,384 tokens
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next
- **THEN** it prints a time for each kernel, for one layer and for 12 layers
