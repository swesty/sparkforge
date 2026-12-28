# Spec Delta: kernel-codegen

## ADDED Requirements

### Requirement: QSA prefill kernels leave decode's caches

For 1 to T tokens from any position, `qsa_prefill_prep` SHALL append K and V in FP8, write the compressed key of every group the chunk completes and update the raw key ring with the bits that the decode kernels leave when they run the same tokens one by one. It SHALL write nothing before the chunk's first position or after its last.

#### Scenario: Chunk that starts inside a group
- **WHEN** a chunk starts at position 5,002
- **THEN** the group's compressed key uses the ring's keys for positions 5,000 and 5,001

#### Scenario: Decode continues
- **WHEN** 100 tokens run as one chunk and again token by token
- **THEN** the ring, the compressed keys, K and V are bitwise equal

### Requirement: The prefill selection is the decode selection

`qsa_prefill_select` SHALL give each token the 512 complete groups that end at or before it with the largest scores, NaN first and ties to the lower group id, or all of them when there are no more than 512. It SHALL always add the incomplete group at the token's own position. Its output SHALL be one list per 4 tokens, each entry naming a group once with the tokens that selected it, in an order that does not vary between runs.

#### Scenario: Ties at the last place
- **WHEN** several groups share the score of the 512th place
- **THEN** the lower ids are selected

#### Scenario: Short context
- **WHEN** no token of a block has more than 512 complete groups before it
- **THEN** all of them are selected and the block computes no score

### Requirement: Prefill attention reads only what a token selected

`qsa_prefill_attention` SHALL compute, for each token, decode's gated attention over that token's selected positions up to its own, with K and V read in FP8. Bytes past the token count or the end of a list SHALL NOT be read as K or V.

#### Scenario: Unwritten cache after the chunk
- **WHEN** the cache holds NaN bytes after the chunk's last position
- **THEN** every output value is finite

#### Scenario: NaN value that one token of a block selected
- **WHEN** V holds a NaN byte at a position that only some of a block's tokens selected
- **THEN** that dimension is NaN in the outputs of those tokens and heads, and every other output keeps its bits

### Requirement: QSA prefill launches go through checked host calls

The host call SHALL refuse, before any launch and naming the buffer, a chunk outside 1 to T tokens or past the model's positions, a buffer too short or misaligned for the chunk, and a written buffer that overlaps another buffer of the call.

#### Scenario: Chunk past the last position
- **WHEN** 2 tokens start at position 262,143 of 262,144
- **THEN** the call fails naming the model's positions, and nothing is launched

#### Scenario: One buffer for K and V
- **WHEN** the value cache is the key cache's buffer
- **THEN** the call fails stating that the two overlap
