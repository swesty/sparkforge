## MODIFIED Requirements

### Requirement: Every decode GEMV class has a plan at each verify width

For each verify width M, the plan SHALL contain a variant of each of the following decode kernels that has an M = 1
plan:

- every BF16 GEMV, including one the plan stores in the 12-bit form;
- every MXFP8 GEMV;
- every dense NVFP4 GEMV;
- the HyperConnection down and up kernels;
- the MoE router;
- the mixed MoE layer's gate/up and down kernels;
- the GDN recurrence.

Each variant SHALL record M, its grid and its shared-memory bytes.

#### Scenario: Flash Next at M = 5
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned with `--verify-rows 5`
- **THEN** `gdn_in_proj`, `lm_head`, the three HyperConnection kernels, `moe_router`, both mixed MoE kernels and `gdn_recurrence` each have a width-5 variant

## ADDED Requirements

### Requirement: The width-M GDN recurrence records its log bytes

The GDN recurrence's width variant SHALL record the bytes that one token's log entry takes in a layer.

#### Scenario: Flash Next's recurrence log
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned with any verify width
- **THEN** the recurrence variant records 49,344 bytes a token for a layer: for each of 48 value heads one FP32 decay, 128 key values and 128
  update values

### Requirement: An MXFP8 width variant takes two rows per warp over long activation rows

An MXFP8 width variant SHALL compute two output rows per warp when its M activation rows take at least 64 KiB (M × 2 × K bytes) and the
number of output rows is even, and one row per warp otherwise. The fused GDN input projection SHALL take one row per warp at any length, because
each of its warps carries one channel's convolution state. Its grid SHALL cover every output row once.

#### Scenario: gdn_out_proj at width 8
- **WHEN** Flash Next is planned with `--verify-rows 8`
- **THEN** `gdn_out_proj`'s width-8 variant (K 6,144, 98,304 B of activations) has 2 rows per warp and a grid of 160

#### Scenario: gdn_in_proj at width 8
- **WHEN** Flash Next is planned with `--verify-rows 8`
- **THEN** `gdn_in_proj`'s width-8 variant (K 2,560, 40,960 B of activations) has 1 row per warp

### Requirement: The width-M gate/up reserves shared memory for one block per SM

The mixed MoE layer's width-M gate/up plan SHALL request enough dynamic shared memory that only one of its blocks fits on an SM, within
the per-block limit and never less than the activation rows it stages. The width-M down plan SHALL request only what it stages.
A block SHALL stage the rows of every K split, and in down every (group, split), that its warps read.

#### Scenario: Flash Next at width 5
- **WHEN** Flash Next is planned with `--verify-rows 5`
- **THEN** two width-5 gate/up blocks do not fit in one SM's shared memory, and two width-5 down blocks do

#### Scenario: Tiles that do not fill whole blocks
- **WHEN** a mixed MoE layer with hidden 256, expert width 64 and 128 experts is planned with `--verify-rows 2`
- **THEN** both width-2 kernels are planned, and down requests room for 3 (group, split) pairs, the most any 8 consecutive
  warps reach into
