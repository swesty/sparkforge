## ADDED Requirements

### Requirement: Verify widths are a plan option

The plan SHALL take a set of verify widths. A width is a number M of activation rows that one decode kernel launch
computes, from 2 to 8.

- The set SHALL be given by `--verify-rows` on `plan`, `generate` and `verify`, as comma-separated integers.
- The plan SHALL sort the set and remove duplicates.
- A width outside 2..8 SHALL be rejected with an error naming it.

#### Scenario: Widths normalized
- **WHEN** `--verify-rows 8,5,5,4` is given
- **THEN** the plan records the widths 4, 5 and 8

#### Scenario: Width out of range
- **WHEN** `--verify-rows 9` is given
- **THEN** planning fails with an error naming width 9 and the range 2..8

### Requirement: A plan without verify widths is unchanged

With no verify widths given, the plan JSON SHALL NOT contain a verify-width field, and every plan, generated source and
cache key SHALL be byte-identical to the same config planned before this option existed.

#### Scenario: No widths
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned without `--verify-rows`
- **THEN** the plan JSON and the cache key equal those of the same config planned before verify widths existed

### Requirement: Every decode GEMV class has a plan at each verify width

For each verify width M, the plan SHALL contain a variant of each of the following decode kernels that has an M = 1
plan:

- every BF16 GEMV, including one the plan stores in the 12-bit form;
- every MXFP8 GEMV;
- every dense NVFP4 GEMV;
- the HyperConnection down and up kernels;
- the MoE router;
- the mixed MoE layer's gate/up and down kernels.

Each variant SHALL record M, its grid and its shared-memory bytes.

#### Scenario: Flash Next at M = 5
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned with `--verify-rows 5`
- **THEN** `gdn_in_proj`, `lm_head`, the three HyperConnection kernels, `moe_router` and both mixed MoE kernels each have a width-5 variant

### Requirement: A width variant records the bytes it reads

A dense variant's weight bytes SHALL equal its M = 1 kernel's weight bytes, because each weight is read once for all M
rows. For a linear stored in the 12-bit form these are the packed bytes. A routed-expert variant SHALL record its bytes per distinct expert, together with the largest possible distinct
count U_max = min(M × experts per token, experts per layer).

#### Scenario: Flash Next bytes at M = 5
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned with `--verify-rows 5`
- **THEN** each dense variant's weight bytes equal its M = 1 kernel's
- **AND** the MoE variants record U_max 50

#### Scenario: Flash Next at M = 8
- **WHEN** the same config is planned with `--verify-rows 8`
- **THEN** the MoE variants record U_max 80

### Requirement: A row's reduction does not depend on the verify width

A variant's per-row reduction SHALL be the same as the M = 1 kernel's for that row:

- the same K-split count and split boundaries;
- the same lane slicing of K;
- the same rows-of-a-warp reduction.

The K-split of an NVFP4 GEMV, and of each expert of the mixed MoE layer, SHALL be computed once per linear and used at
every width. Rows per warp MAY differ by width.

#### Scenario: NVFP4 split fixed
- **WHEN** a dense NVFP4 GEMV is planned with M = 1 and with verify widths 4, 5 and 8
- **THEN** every width records the same split count and K tiles per split as M = 1

### Requirement: Width variants respect shared-memory and register limits

A staged variant takes M × 2 × K bytes of shared memory for its M activation rows.

- When that exceeds the per-block shared-memory limit, the plan SHALL still record the variant, SHALL add a note naming
  it, its width and its bytes, and codegen SHALL leave it `planned`.
- A BF16 variant, in either storage form, SHALL start from the first of 4, 2, 1 rows per warp that meets both of these:
  - it satisfies the M = 1 grid rule;
  - rows per warp × M is at most 16.

#### Scenario: Largest Flash Next staging
- **WHEN** `lm_head` (BF16, K 2,560) is planned at width 8
- **THEN** it stages 40,960 B, which fits the 101,376 B limit, and it has no shared-memory note

#### Scenario: lm_head at width 8
- **WHEN** Flash Next's `lm_head` is planned at width 8
- **THEN** its variant uses 2 rows per warp (2 × 8 = 16 accumulators)

#### Scenario: 12-bit lm_head at width 5
- **WHEN** Flash Next is planned with `--bf16-storage bf12 --verify-rows 5`
- **THEN** `lm_head` has a width-5 variant in the 12-bit form, with the packed bytes of its M = 1 kernel

### Requirement: An MXFP8 width variant reads x directly where staging costs occupancy

An MXFP8 width variant SHALL read its activation rows from global memory through L1 and L2, with no dynamic shared
memory and no staging barrier, when staging all M rows would fit fewer than 3 CTAs per SM by shared memory alone
(the target's shared memory per SM divided by M × 2 × K plus the 1,024 B reserved per block). It SHALL stage them
otherwise. The plan SHALL record the choice on the variant, and SHALL leave it out of the plan for a staged one.

#### Scenario: gdn_out_proj at width 8
- **WHEN** Flash Next is planned with `--verify-rows 8`
- **THEN** `gdn_out_proj`'s width-8 variant reads x directly with 0 B of dynamic shared memory, where staging would
  take 98,304 B and fit 1 CTA per SM

#### Scenario: gdn_in_proj at widths 6 and 7
- **WHEN** Flash Next is planned with `--verify-rows 6,7`
- **THEN** `gdn_in_proj`'s width-6 variant stages 30,720 B (3 CTAs per SM) and its width-7 variant reads x directly

### Requirement: A 12-bit width variant keeps the M = 1 kernel's CTAs per SM

After the rows-per-warp rule above, a width variant in the 12-bit form SHALL take the next smaller allowed rows per
warp while the planner's register table for the 12-bit width kernel (nvcc counts) fits it in fewer CTAs per SM than
the 12-bit M = 1 kernel, unless shared memory holds every allowed choice to the same number. The plan SHALL add a
note naming the variant, both rows-per-warp values and their CTAs per SM.

#### Scenario: 12-bit lm_head at width 4
- **WHEN** Flash Next is planned with `--bf16-storage bf12 --verify-rows 4`
- **THEN** `lm_head`'s width-4 variant uses 2 rows per warp, and the plan has a note that it moved from 4
- **AND** planned with `--bf16-storage checkpoint`, `lm_head`'s width-4 variant keeps 4 rows per warp
