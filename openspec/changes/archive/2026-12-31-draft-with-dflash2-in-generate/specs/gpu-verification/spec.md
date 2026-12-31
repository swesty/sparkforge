## ADDED Requirements

### Requirement: A drafter's round is checked against plain decode

A check on a checkpoint's weights SHALL run rounds whose drafts are the drafter's own, and rounds whose drafts are plain
decode's next j tokens and then a wrong one, for every j from 0 to k. The output SHALL equal plain decode's. After each round
the tapped rows and the cache entries of the committed positions SHALL equal, bit for bit, those of the same context
computed from plain decode's streams.

#### Scenario: Every accepted count
- **WHEN** the small checkpoint is checked with 4 drafts on a GB10
- **THEN** rounds that accept 0, 1, 2, 3 and 4 drafts occur, and output, taps and cache match

#### Scenario: A wrong tap
- **WHEN** a tap reads another layer's streams
- **THEN** the check fails

#### Scenario: A prompt in chunks
- **WHEN** a prompt of two whole chunks and 5 tokens is taken in, longer than the drafter's window
- **THEN** the cache equals the one computed from the chunks' own streams, for exactly the positions in the window
