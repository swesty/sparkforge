# Design: prefill kernels for Flash Next's sparse attention

Labels: **measured** on spark-5 (GB10, driver 580.178.04, CUDA 13.0), **code** in this repository, **arithmetic**,
**unverified**. Prototype times are cold-L2 medians of 20 from probes:SHA-757-qsa-prefill/, over the groups that the real
model selected on a 14,536-token prompt.

## Context

A token's query heads read K and V at up to 2,051 positions: 512 groups of 4 and up to 3 tokens of the incomplete group at
its own position (code, `src/qsa.rs`). There are 24 query heads over 2 K/V heads, head dimension 256, K and V in FP8.
A chunk of 16,384 tokens appends 16.8 MB of K and V (arithmetic), which fits in the 24 MiB L2.

## Decisions

### D1. Four neighbouring tokens share a block

Neighbouring tokens select much the same groups. A block takes 4 tokens and one K/V head, and reads the union of their groups
once.

| attention design, 14,536 tokens | time (measured, prototype) |
|---|---:|
| One token a block | 31.4 ms |
| 8 tokens, heads on the matrix rows | 18.5 ms |
| 5 tokens, heads on the matrix rows, 3-tile ring | 13.6 ms |
| 4 tokens, tokens on the matrix rows (chosen) | 12.9 ms |
| the same with an unsorted union | 14.5 ms |

One token a block also wastes a quarter of the tensor work: 12 heads fill 12 of the 16 rows of an MMA tile.

### D2. The list says which tokens want each group

A list entry is `group << 16 | mask`, one mask bit per token of the block. Entries are sorted by how many attention warps
need them, so a warp skips a 16-position slice that none of its tokens selected. This leaves 1.26 times the least possible matrix
work (arithmetic over the recorded selections). Group ids take 16 bits, enough for 262,144 positions.

### D3. The selection keeps a bounded buffer per token, not a score matrix

Scores for 16,384 tokens against 4,096 groups would take 268 MB (arithmetic). Instead each token keeps up to 2,048
candidates in shared memory and cuts them to the best 512 when the buffer fills. The order is decode's: larger score, NaN
first, then the lower group id. The cost grows with the position: 2.15 ms for 16,384 tokens from position 0 and 5.2 ms from
16,384 (measured, prototype).

### D4. K and V stay FP8 until the matrix product

The attention copies FP8 tiles to shared memory and widens them to FP16 as it loads them. Two blocks then fit an SM (49,504 B
each). Query normalization and rotation happen in the attention's prologue, so rotated queries are never stored.

### D5. Bytes that no token may read are zeros, not masked out

The padding of a list and positions past the chunk are copied from a constant zero. A zero weight is not enough: 0 times a NaN
byte is NaN.

A NaN byte of V at a position that only some of the block's tokens selected needs more, because the tokens share the matrix
product. After the last tile the block checks its outputs. Only if one is NaN, it walks the list again with the NaN bytes of V
as zeros, and a second product, of NaN flags and "this token selected it", marks the outputs that are NaN in decode. Finite
caches cost one vote per block. A block with a NaN output costs about twice as much.

The second walk has its own six barriers. With the first walk's barriers, initialized again, it hung on every list longer than
one tile (measured). The likely cause is that PTX wants `mbarrier.inval` before a second `mbarrier.init`, or that a late
arrival of the first walk reached the new barrier (unverified).

### D6. Shapes are Flash Next's only

The kernels hold 24 over 2 heads of 256, an index of 4 heads of 128 and groups of 4. Every shipped config with QSA has them.
Another shape gets a note, not a slower fallback.

## Risks

- **`verify` no longer sees a read of unwritten positions after the chunk.** The second walk removes their NaN from the
  outputs, so such a bug costs time and a read of up to 3 positions, not a wrong value.
- **The output is not bitwise decode's.** Positions are summed in another order. The caches are bitwise equal, so
  decode continues from the same state.
- **A cut inside a block changes output bits** for the tokens after it, within tolerance. The caches stay bitwise equal.
- The operands in `verify` are random. Only the index queries of neighbouring tokens are correlated, to give the unions a
  realistic size.
