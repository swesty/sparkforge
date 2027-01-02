## ADDED Requirements

### Requirement: Mixers that store once equal mixers that store twice

For a plan with the one pass, `verify` SHALL run two mixers in a row, once with both storing the combined streams and once with only the second storing them, at every length of the mixer checks and in the stream layouts a chunk uses. The first SHALL run as a first and as a combining mixer, and both outputs, BF16 and the planned MXFP8, SHALL be compared. Any bit that differs, and any changed value outside the chunk's own tokens, SHALL fail the row.

#### Scenario: Flash Next at 16K
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next on a GB10
- **THEN** the pair rows pass at every length with 0 values different

#### Scenario: The held output is left out
- **WHEN** the second mixer does not add the output that was pending at the first
- **THEN** the pair row fails

### Requirement: A layer's two mixers are timed as a pair

With `--bench`, for a plan with the one pass, `verify` SHALL time a layer's two mixers at the planned tokens, each pair on an idle stream after an L2 eviction: once with the streams stored by the second only, as a chunk runs them, and once with both storing them.

#### Scenario: Flash Next at 16,384 tokens
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next
- **THEN** it prints one time for two mixers that store their streams once and one for two that store them twice
