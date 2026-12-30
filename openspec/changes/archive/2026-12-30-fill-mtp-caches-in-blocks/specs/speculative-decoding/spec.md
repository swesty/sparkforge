# Spec Delta

## MODIFIED Requirements

### Requirement: The MTP layer pairs each position with the next token

MTP position t SHALL take the embedding of token t + 1 and the target's final pre-mixer residual streams at t, and
predict token t + 2. After prefill, the MTP layer SHALL have written its cache entries for every prompt position before
the last, and the first round SHALL run it at the last prompt position from the first output token and the target's
streams there.

#### Scenario: First draft after prefill
- **WHEN** a 100-token prompt is prefilled and token y is sampled at position 100
- **THEN** the MTP cache holds positions 0..98 before the first round, and the first draft is the MTP prediction at position 99 from y and the target's streams at 99

## ADDED Requirements

### Requirement: The MTP prefill computes only the MTP layer's caches

The MTP prefill SHALL run the MTP layer only through its last cache write. After a prompt ingested in chunks it SHALL run
over blocks of prompt positions with prefill GEMMs, and otherwise in groups of 8 positions with single positions after
the last whole group. A plan that lacks a kernel for blocks SHALL say so in a note and use the groups. Admission SHALL
count the blocks' scratch where it exceeds the prompt chunk's own memory, which is free by then.

#### Scenario: Flash Next prompt in chunks
- **WHEN** `generate --mtp 4` takes in a 16,384-token Flash Next prompt in chunks
- **THEN** the MTP prefill covers positions 0..16,382 in blocks of up to 2,048, and launches no MoE, attention or final-mixer kernel for them

#### Scenario: Token by token
- **WHEN** `generate --mtp 4 --token-by-token` takes in a prompt
- **THEN** the MTP layer's caches equal, bit for bit, those of the whole layer run one position at a time
