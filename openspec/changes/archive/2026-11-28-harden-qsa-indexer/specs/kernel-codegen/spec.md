## MODIFIED Requirements

### Requirement: The QSA indexer prepares queries and compresses keys like the reference

`qsa_index_prep` SHALL, at `*pos_p`, Gemma-RMSNorm each index-query head with the shared weight (`x·rsqrt(mean x² + eps)·(1 + w)`, to bf16), apply NeoX RoPE to its rotary dims (f32 angle, exact sin/cos) and put the raw key in ring slot pos % R. When pos completes a group, it SHALL write to `comp[pos / R]` the mean of its R raw keys (f32 adds in position order, then a divide by R, rounded, subnormals kept; to bf16), normalized with the key weight and rotated at the group's first position.

#### Scenario: First and last positions
- **WHEN** positions 0 to 7 and 262,136 to 262,143 run in order
- **THEN** the four compressed groups equal the CPU reference bitwise and every query is within one bf16 rounding of it

#### Scenario: Cancelling keys
- **WHEN** a group's raw keys hold 1, 2^-24, -1 and 0 in one coordinate and 0 everywhere else
- **THEN** its representative is exactly 0, as the f32 mean is (an f64 mean would keep 2^-26)
