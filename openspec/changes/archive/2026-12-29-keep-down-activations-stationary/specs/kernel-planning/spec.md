# Spec Delta

## ADDED Requirements

### Requirement: The down kernel's activations are stationary where they fit

The grouped plan SHALL record whether a `down` block keeps 64 rows' whole activations in shared memory while it runs every N-tile of its N group. It SHALL do so exactly when that memory, with 2 weight stages, is within the limit that fits two blocks on an SM. Otherwise a `down` block SHALL cover one N-tile and stream its rows' activations with the weights. The launch grid SHALL follow the recorded form.

#### Scenario: Flash Next
- **WHEN** Flash Next (expert width 640) is planned for GB10 with 16,384 prompt tokens
- **THEN** `down` is stationary at 43,776 bytes, with two 64-row blocks for each 128-row M-tile in a launch

#### Scenario: Experts too wide
- **WHEN** Inkling 2 mini (expert width 1,152) is planned for GB10 with 16,384 prompt tokens
- **THEN** 62,208 bytes do not fit, so `down` streams its rows in 2 stages of BM = 128, 43,008 bytes, with one block per N-tile of its group of 3

## MODIFIED Requirements

### Requirement: The grouped plan fits two blocks on an SM

A grouped prefill GEMM block's shared memory SHALL be at most half the target's shared memory per SM less the 1,024 bytes reserved per block, and at most the per-block limit. A kernel that streams its rows SHALL use the most stages among 2, 3 and 4 that fit, with `gate_up`'s epilogue (BM × 68 f32) as a floor on its bytes. The plan SHALL record each kernel's bytes. When 2 such stages do not fit, no grouped plan SHALL be recorded and a note SHALL say why.

#### Scenario: GB10
- **WHEN** Flash Next is planned for GB10 with 16,384 prompt tokens, and again with 4,096
- **THEN** `gate_up` gets 2 stages, 43,008 bytes, in the first plan and 3 stages, 46,592 bytes, in the second, and `down` gets 2 stages, 43,776 bytes, in both, all within the 50,176 bytes that let two blocks share an SM

#### Scenario: Smaller target
- **WHEN** the same model is planned for 16,384 tokens on a target with 40,960 bytes per block and GB10's 102,400 bytes per SM
- **THEN** no grouped plan is recorded, and a note names the 43,008 bytes 2 stages need and the 40,960-byte limit

#### Scenario: Smaller target, 4K chunk
- **WHEN** the same model is planned for 4,096 tokens on a target with 40,960 bytes per block and GB10's 102,400 bytes per SM
- **THEN** the grouped kernels get BM = 64 and 2 stages, 31,232 bytes, and `down` streams its rows

#### Scenario: Smaller SM
- **WHEN** the same model is planned for 4,096 tokens on a target with 49,152 bytes per SM and GB10's 101,376 bytes per block
- **THEN** no grouped plan is recorded, and a note names the 31,232 bytes 2 stages need and the 23,552 bytes each of two blocks may take

### Requirement: The down kernel's N groups keep the accumulator slice in L2

The grouped `down` plan SHALL group G of the hidden width's 128-column N-tiles, where G is the largest divisor of hidden / 128 for which the BF16 accumulator slice, T x G x 128 x 2 bytes, is at most half the target's L2 when `down` streams its rows. When `down` is stationary, the slice SHALL be at most a third of the L2 and G at most 5. When no divisor fits, G SHALL be 1. Every M-tile SHALL run for one group before any M-tile starts the next group.

#### Scenario: Flash Next at two chunk sizes on GB10
- **WHEN** the group is sized for 16,384 tokens, and again for 4,096 tokens (hidden 2,560, so 20 N-tiles; L2 24 MiB)
- **THEN** G is 2 for the first (8 MiB) and 5 for the second (5 MiB)

#### Scenario: Flash Next at 2,048 and 8,192 tokens on GB10
- **WHEN** the group is sized for 2,048 tokens, and again for 8,192 tokens
- **THEN** G is 5 for the first, the longest walk, though 10 N-tiles would be 5 MiB, and 4 for the second (8 MiB)

#### Scenario: Streamed rows
- **WHEN** Inkling 2 mini's group is sized for 16,384 tokens on GB10 (hidden 2,304, so 18 N-tiles)
- **THEN** G is 3, a 12 MiB slice

#### Scenario: One tile over half the L2
- **WHEN** Flash Next is planned for 49,152 and for 49,153 tokens on GB10
- **THEN** G is 1 for both: one tile's slice is exactly 12 MiB for the first and over it for the second, which still gets a grouped plan

#### Scenario: One tile over a third of the L2
- **WHEN** Flash Next is planned for 32,768 and for 32,769 tokens on GB10
- **THEN** G is 1 for both: one tile's slice is exactly 8 MiB for the first and over it for the second, which still gets a grouped plan
