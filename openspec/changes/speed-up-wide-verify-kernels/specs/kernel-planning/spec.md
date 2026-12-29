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

### Requirement: An MXFP8 width variant reads x directly where staging costs occupancy

An MXFP8 width variant without the 64-row block SHALL read its activation rows through L1 and L2, with no dynamic shared memory and no
staging barrier, when M × 2 × K bytes plus the 1,024 B reserved per block would fit fewer than 3 CTAs in an SM's shared memory. It SHALL
stage them whole otherwise. The plan SHALL record on a variant that it reads x directly or stages it in tiles, and nothing for one staged whole.

#### Scenario: gdn_in_proj at widths 6 and 7
- **WHEN** Flash Next is planned with `--verify-rows 6,7`
- **THEN** `gdn_in_proj`'s width-6 variant stages 30,720 B (3 CTAs per SM) and its width-7 variant reads x directly

#### Scenario: gdn_out_proj at width 8
- **WHEN** Flash Next is planned with `--verify-rows 8`
- **THEN** `gdn_out_proj`'s width-8 variant stages x in tiles, where whole staging would take 98,304 B and fit 1 CTA per SM

## ADDED Requirements

### Requirement: The width-M GDN recurrence records its log bytes

The GDN recurrence's width variant SHALL record the bytes that one token's log entry takes in a layer.

#### Scenario: Flash Next's recurrence log
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned with any verify width
- **THEN** the recurrence variant records 49,344 bytes a token for a layer: for each of 48 value heads one FP32 decay, 128 key values and 128
  update values

### Requirement: An MXFP8 width variant with long rows computes 64 output rows a block

An MXFP8 width variant SHALL run 16 warps of 4 output rows, its activation rows staged 512 columns at a time, when whole staging would fit
fewer than 3 CTAs per SM, K is at least 4,096 and a multiple of 512, N is a multiple of 4, and the grid keeps at least 40 blocks. Any other
MXFP8 width variant, and the fused GDN input projection at any K, SHALL take one row per warp and the M = 1 kernel's warps.

#### Scenario: gdn_out_proj at widths 2, 3 and 8
- **WHEN** Flash Next is planned with `--verify-rows 2,3,8`
- **THEN** `gdn_out_proj` (K 6,144) has 16 warps, 4 rows per warp and a grid of 40 at widths 3 and 8, with 3,072 B and 8,192 B of dynamic shared memory
- **AND** at width 2 it has 8 warps, 1 row per warp and stages 24,576 B whole

#### Scenario: gdn_in_proj at width 8
- **WHEN** Flash Next is planned with `--verify-rows 8`
- **THEN** `gdn_in_proj`'s width-8 variant (K 2,560) has 8 warps and 1 row per warp

### Requirement: A wide HyperConnection down computes two output rows a block

The width variant of a HyperConnection down kernel SHALL compute two output rows per block from width 8, when the low-rank and the injection
row counts are both even, so each block's rows belong to one matrix. Below width 8, or with an odd count, it SHALL compute one.

#### Scenario: Flash Next at widths 7 and 8
- **WHEN** Flash Next is planned with `--verify-rows 7,8`
- **THEN** `hc_down_inject` (324 rows) has a grid of 324 at width 7 and 162 at width 8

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
