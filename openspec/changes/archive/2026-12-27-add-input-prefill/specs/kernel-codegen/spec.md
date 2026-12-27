# Spec Delta: kernel-codegen

## ADDED Requirements

### Requirement: The embedding prefill kernel fills every stream and the token history

`embed_prefill` SHALL copy each token's embedding row bitwise into every residual stream of that token's row, and write the token's id at its own position in the token history. It MUST NOT write a row or a position past the chunk.

#### Scenario: Nine tokens from position 14
- **WHEN** it runs for 9 tokens from position 14
- **THEN** positions 14 to 22 of the history hold the ids, and no other position or row is written

### Requirement: The PLE prefill kernels compute what decode computes

For 1 to T tokens from any position, the PLE prefill kernels SHALL decode the packed rows, project them to keys and values, and gate, normalize, convolve and add them to the residual with the BF16 rounding points of the decode kernels. A tap before position 0 SHALL count as zero, and a tap before the chunk SHALL be read from the history ring. The optional pending block output SHALL be added to the residual first, as decode does.

#### Scenario: Chunk that starts mid-prompt
- **WHEN** a chunk starts at position 14 with a full ring
- **THEN** its first 9 tokens read their earlier taps from the ring

#### Scenario: Chunk of one token
- **WHEN** the chunk holds one token
- **THEN** its output and ring match the decode kernels' for that token within tolerance

### Requirement: The PLE history ring advances by the chunk's tokens

After a chunk of M tokens the ring SHALL hold the normalized rows of the last 9 positions at their `position % 9` slots. A chunk shorter than 9 tokens MUST leave the older rows it does not replace, and no ring slot MAY change before the chunk's tokens have read it.

#### Scenario: Chunk shorter than the ring
- **WHEN** a chunk of 8 tokens follows a full ring
- **THEN** 8 slots hold new rows and the ninth is unchanged

### Requirement: Input prefill launches go through checked host calls

The host calls SHALL refuse, before any launch and naming the buffer, a chunk outside 1 to T tokens, a position past the last one, a buffer too short or misaligned for the chunk, and a written buffer that overlaps another buffer of the call. The whole embedding table SHALL count as in use, because an id can name any of its rows.

#### Scenario: Output given as the residual
- **WHEN** the PLE stage's output is the residual buffer
- **THEN** the call fails stating that the output overlaps the residual, and nothing is launched

#### Scenario: Output inside the embedding table
- **WHEN** the embedded rows start in the table's second row
- **THEN** the call fails stating that they overlap the table

#### Scenario: Empty chunk
- **WHEN** the call is given 0 tokens
- **THEN** it fails stating the allowed range
