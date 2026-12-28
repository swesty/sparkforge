## MODIFIED Requirements

### Requirement: Prefill attention reads only what a token selected

`qsa_prefill_attention` SHALL compute, for each token, decode's gated attention over that token's selected positions up to its own, with K and V read in FP8. It SHALL scale the FP32 dot product, as decode does, and not the query before it. Bytes past the token count or the end of a list SHALL NOT be read as K or V.

#### Scenario: Unwritten cache after the chunk
- **WHEN** the cache holds NaN bytes after the chunk's last position
- **THEN** every output value is finite

#### Scenario: NaN value that one token of a block selected
- **WHEN** V holds a NaN byte at a position that only some of a block's tokens selected
- **THEN** that dimension is NaN in the outputs of those tokens and heads, and every other output keeps its bits

#### Scenario: Exactly equal scores
- **WHEN** the dot products of a query with two selected keys both cancel to zero
- **THEN** both positions get the same weight
