## ADDED Requirements

### Requirement: W4A4 routed experts get a grouped prefill plan

When a model's routed-expert linears are NVFP4 with static activation scales (`Nvfp4`, not `Nvfp4WeightOnly`) and both the hidden width and the expert width are multiples of 128, the planner SHALL record one grouped prefill plan per model for `gemm_moe_gate_up_fp4` and `gemm_moe_down_fp4`, with BN = BK = 128, 8 warps, and a block size of 64 or 128 rows.

#### Scenario: Flash Next
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** the plan has a grouped prefill plan for 512 experts, top-10, `gate_up` N = 1,280 and K = 2,560, `down` N = 2,560 and K = 640

#### Scenario: Weight-only experts
- **WHEN** a model's routed experts are `Nvfp4WeightOnly`
- **THEN** no grouped prefill plan is recorded, and the plan notes that its routed experts have no activation scale for W4A4 prefill

#### Scenario: Width that does not tile
- **WHEN** a W4A4 model's expert width is 704
- **THEN** no grouped prefill plan is recorded, and a note names the expert width and the 128 it must divide by

### Requirement: The grouped plan's block rows follow the average rows per expert

The grouped prefill plan SHALL use BM = 128 rows when the planned prompt tokens times experts per token, divided by the number of experts, is at least 256, and BM = 64 otherwise.

#### Scenario: Flash Next at two chunk sizes
- **WHEN** Flash Next is planned with 16,384 prompt tokens, and again with 4,096
- **THEN** the first plan has BM = 128 (320 rows per expert on average) and the second BM = 64 (80)

### Requirement: The grouped plan fits its pipeline in one block's shared memory

The grouped prefill plan SHALL use the most stages among 2, 3 and 4 whose padded operand and scale buffers fit the target's shared memory per block, counting `gate_up`'s epilogue staging (BM × 132 f32) as a floor on its bytes, and SHALL record each kernel's bytes. When 2 stages do not fit, no grouped plan SHALL be recorded and a note SHALL say why.

#### Scenario: GB10
- **WHEN** Flash Next is planned for GB10
- **THEN** each grouped kernel's recorded shared memory is at most 101,376 bytes

#### Scenario: Smaller target
- **WHEN** the same model is planned for 16,384 tokens on a target with 49,152 bytes per block
- **THEN** no grouped plan is recorded, and a note names the 68,608 bytes `gate_up` needs with its epilogue and the 49,152-byte limit

#### Scenario: Smaller target, 4K chunk
- **WHEN** the same model is planned for 4,096 tokens on a target with 49,152 bytes per block
- **THEN** the grouped kernels get BM = 64 and 3 stages, 46,592 bytes

### Requirement: The grouped grid is bounded without reading the route table

The grouped plan SHALL bound the M-tiles of a chunk of T tokens as floor(T x k / BM) + min(E, T x k), where k is experts per token and E is the number of experts, so a launch needs no device-to-host read of the route table. Blocks past the table's tile count SHALL exit without writing.

#### Scenario: Flash Next 16K chunk
- **WHEN** the grid is sized for 16,384 tokens at BM = 128
- **THEN** it allows 1,280 + 512 = 1,792 M-tiles

### Requirement: The grouped plan's M-tile bound fits CUDA's grid height

The M-tile bound is the grouped GEMMs' grid height, so a chunk whose bound exceeds 65,535 SHALL get no grouped plan and a note naming the bound.

#### Scenario: Largest Flash Next chunk
- **WHEN** Flash Next is planned for 832,307 and for 832,308 tokens
- **THEN** the first plan's bound is 65,535, and the second gets no grouped plan and a note naming 65,536 M-tiles

### Requirement: The down kernel's N groups keep the accumulator slice in L2

The grouped `down` plan SHALL group G of the hidden width's 128-column N-tiles, where G is the largest divisor of hidden / 128 for which the BF16 accumulator slice, T x G x 128 x 2 bytes, is at most half the target's L2, and at least 1. Every M-tile SHALL run for one group before any M-tile starts the next group.

#### Scenario: Flash Next at two chunk sizes on GB10
- **WHEN** the group is sized for 16,384 tokens, and again for 4,096 tokens (hidden 2,560, so 20 N-tiles; L2 24 MiB)
- **THEN** G is 2 for the first (8 MiB) and 10 for the second (10 MiB)
