## RENAMED Requirements

- FROM: `### Requirement: The grouped plan fits its pipeline in one block's shared memory`
- TO: `### Requirement: The grouped plan fits two blocks on an SM`

## MODIFIED Requirements

### Requirement: The grouped plan fits two blocks on an SM

A grouped prefill GEMM block's shared memory SHALL be at most half the target's shared memory per SM less the 1,024 bytes reserved per block, and at most the per-block limit. The plan SHALL use the most stages among 2, 3 and 4 that fit, with `gate_up`'s epilogue (BM × 68 f32) as a floor on its bytes, and SHALL record each kernel's bytes. When 2 stages do not fit, no grouped plan SHALL be recorded and a note SHALL say why.

#### Scenario: GB10
- **WHEN** Flash Next is planned for GB10 with 16,384 prompt tokens, and again with 4,096
- **THEN** the first plan's grouped kernels get 2 stages, 43,008 bytes, and the second's 3 stages, 46,592 bytes, both within the 50,176 bytes that let two blocks share an SM

#### Scenario: Smaller target
- **WHEN** the same model is planned for 16,384 tokens on a target with 40,960 bytes per block and GB10's 102,400 bytes per SM
- **THEN** no grouped plan is recorded, and a note names the 43,008 bytes 2 stages need and the 40,960-byte limit

#### Scenario: Smaller target, 4K chunk
- **WHEN** the same model is planned for 4,096 tokens on a target with 40,960 bytes per block and GB10's 102,400 bytes per SM
- **THEN** the grouped kernels get BM = 64 and 2 stages, 31,232 bytes

#### Scenario: Smaller SM
- **WHEN** the same model is planned for 4,096 tokens on a target with 49,152 bytes per SM and GB10's 101,376 bytes per block
- **THEN** no grouped plan is recorded, and a note names the 31,232 bytes 2 stages need and the 23,552 bytes each of two blocks may take
