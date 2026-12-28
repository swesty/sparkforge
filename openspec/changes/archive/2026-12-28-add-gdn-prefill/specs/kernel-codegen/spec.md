# Spec Delta

## ADDED Requirements

### Requirement: The GDN prefill kernel computes what decode computes

For 1 to T tokens, `gdn_prefill` SHALL give the outputs and FP32 state that `gemv_gdn_in_proj`'s convolution and
`gdn_recurrence` give token by token, within tolerance. Its input SHALL be the projection's rows before the convolution. It
SHALL round to BF16 where decode does: after the SiLU, the core output `o`, and `y`. It MAY round state-update operands to
TF32. It SHALL NOT write past the chunk's last row.

#### Scenario: Chunk whose length is not a multiple of 16
- **WHEN** a chunk holds 17 tokens
- **THEN** 17 output rows are written, the state is the one after token 17, and the row after them is untouched

#### Scenario: Chunk that starts mid-prompt
- **WHEN** a chunk starts from the state an earlier chunk left
- **THEN** its first three tokens convolve with that chunk's last raw projection rows

#### Scenario: Chunk split at a block boundary
- **WHEN** 100 tokens run as one chunk, and as a chunk of 48 followed by one of 52
- **THEN** the outputs, the state and the convolution state are bitwise equal

### Requirement: The GDN prefill call leaves decode's state

After a chunk, the layer's recurrent state SHALL hold the FP32 `[HV][DV][DK]` state in place, and its convolution state the
last three raw BF16 projections of each q, k and v channel in decode's `[channel][3]` layout, oldest first. Blocks SHALL
write the new convolution state to a separate tail, which the call then copies, because value heads that share a key head
read the same q and k channels.

#### Scenario: Chunk shorter than the convolution's reach
- **WHEN** a chunk holds one token
- **THEN** each channel's convolution state is its two newest earlier values followed by the token's projection, bitwise as decode leaves it

#### Scenario: Decode continues after a chunk
- **WHEN** a decode step runs after a chunk of 100 tokens
- **THEN** its output matches the one after 100 decode steps within tolerance

### Requirement: The GDN prefill call refuses unusable buffers

Before launching, the call SHALL refuse a chunk of 0 tokens or more than planned, a buffer that is too small, null,
misaligned or wraps past the end of memory, and a written buffer that overlaps any other. The error SHALL name the buffer.

#### Scenario: Tail over the convolution state
- **WHEN** the convolution tail overlaps the layer's convolution state
- **THEN** the call fails before any launch and names both buffers

#### Scenario: Short output
- **WHEN** the output buffer holds one row less than the chunk
- **THEN** the call fails before any launch, and names the output, its bytes and the bytes needed

### Requirement: The GDN prefill kernel's norms and gates stay finite

`gdn_prefill` SHALL match decode's results for q or k elements of 2^57 or more, for outputs whose squares pass FP32, and for
every gate input `gdn_recurrence` covers, at any place in a 16-token block. A decay that underflows FP32 SHALL count as 0
and SHALL NOT change the decays of the tokens after it.

#### Scenario: Extreme token inside a block
- **WHEN** token 5 of a block has q[0] = 2^64, or k[0] = 2^64, or A_log = 128 with a = -128, and the other tokens are ordinary
- **THEN** every output of the block and the state are finite and match the f64 reference

#### Scenario: Full decay followed by ordinary tokens
- **WHEN** token 3 has a = 2^100, so its decay is 0, and tokens 4 to 15 have ordinary gates
- **THEN** the outputs of tokens 4 to 15 match the f64 reference, where a plain running sum of the exponents loses their decays

### Requirement: The GDN prefill kernel states where its block form ends

`gdn_prefill` SHALL be exact to tolerance while the largest state value times the largest scaled q or k value stays below
2^120. Errors SHALL scale with the largest state value a head held during a block, so where updates (not the decay) shrink a
head's state by more than 32 times within a block, `gdn_prefill` MAY differ from decode by more than the tolerance relative
to the new state. The kernel's documentation SHALL say so.

#### Scenario: An update that cancels a large state value
- **WHEN** a state row holds 2^24 and 2^-4 and one token's update cancels the 2^24
- **THEN** the new state is finite and within 1/64 of 2^24, and the decode kernel remains the one that keeps the 2^-4 exactly

### Requirement: The GDN prefill kernel states what TF32 costs a cancelling query

`gdn_prefill` rounds the state to TF32 for its products. Where every output of a head cancels to less than about 2^-11 of its
terms `h_i q_i`, that rounding can be as large as the output, and `gdn_prefill` MAY differ from decode by up to the whole
output. The kernel's documentation SHALL say so.

#### Scenario: A state that differs from its cancelling value by 2^-12
- **WHEN** a head's state rows are all [1 + 2^-12, -1, 0, ...] and one token's q has equal values in those two columns
- **THEN** decode gives a small output that the output norm scales up, `gdn_prefill` may give 0, and the documentation names the case

### Requirement: The GDN prefill kernel's two warp groups meet at unaligned barriers

Barriers that the state warps and the preparation warps reach in different code SHALL NOT use PTX's `.aligned` form, which
requires every thread of the block to execute the same barrier instruction.

#### Scenario: Emitted source
- **WHEN** the Flash Next source is generated
- **THEN** no barrier inside `gdn_prefill`'s two branches is `.aligned` or `__syncthreads()`
