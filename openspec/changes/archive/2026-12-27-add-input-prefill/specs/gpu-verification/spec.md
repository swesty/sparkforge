# Spec Delta: gpu-verification

## ADDED Requirements

### Requirement: Input prefill kernels are checked against f64

`verify` SHALL check each input prefill kernel at 1, 8, 9, 10, 100 and the planned number of tokens, from position 0 and from a later position with a full ring, and the PLE with and without a pending block output. The embedded rows SHALL match bitwise, the projections on sampled rows and columns, and every other output in full, against the f64 reference within `verify`'s tolerance.

#### Scenario: Flash Next at 16K
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next on a GB10
- **THEN** all six kernels pass at every length

#### Scenario: A tap read from the wrong token
- **WHEN** the apply kernel reads a run's earlier taps as zero instead of recomputing them
- **THEN** its row fails

### Requirement: Input prefill checks catch writes past the chunk

Every output buffer SHALL hold a poison value before a check and extend past the chunk's last token. After it, a changed value anywhere past the chunk, or in a scratch slot for new ring rows that the chunk does not fill, SHALL fail its kernel's row.

#### Scenario: One extra token written
- **WHEN** the gather writes one row more than the chunk has tokens
- **THEN** its row fails

#### Scenario: Write beyond the next row
- **WHEN** the gather of an 8-token chunk also writes row 9 and leaves row 8 alone
- **THEN** its row fails

### Requirement: A split prompt chunk equals the whole chunk

`verify` SHALL run one prompt as one chunk and as two, and require the same output, ring and token history bitwise. Both parts SHALL hold at least one token, so a one-token chunk is not split. It SHALL also run the decode kernels token by token over 100 tokens, or the planned tokens if fewer, and require the chunk to agree within tolerance.

#### Scenario: Split inside the ring's reach
- **WHEN** 100 tokens are split after 5
- **THEN** the second chunk's output and the final ring equal the whole chunk's

#### Scenario: Plan of one token
- **WHEN** `verify` runs for a plan of one prefill token
- **THEN** no split is made, and the chunk is compared with the decode kernels

#### Scenario: Commit ignores a short chunk
- **WHEN** the commit kernel copies all 9 rows for a chunk of 5 tokens
- **THEN** the ring's row fails

### Requirement: Input prefill kernels are timed alone and as a stage

With `--bench`, `verify` SHALL time each input prefill kernel and the whole PLE stage at the planned tokens, each launch or stage on an idle stream after an L2 eviction, and report the median, the spread and the GEMMs' TFLOP/s.

#### Scenario: Flash Next at 16,384 tokens
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next
- **THEN** it prints a time for each of the six kernels and for the PLE stage's five launches together
