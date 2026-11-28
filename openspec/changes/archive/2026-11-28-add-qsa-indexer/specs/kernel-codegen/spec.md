## MODIFIED Requirements

### Requirement: Hybrid plans generate no kernels until their op classes exist

For a hybrid plan, code generation SHALL emit source only for op classes whose kernel exists: the
NVFP4 decode GEMVs that tile, the MXFP8 decode GEMVs, and the QSA indexer (two kernels in place of
the planned `qsa_indexer_score_topk`) when the plan has `qsa_indexer`. Every other op class SHALL be
listed as `planned` with no source. Its cache key SHALL include the plan.

#### Scenario: Flash Next emit
- **WHEN** `sparkforge emit configs/qwen3.8-flash-next-nvfp4.json` runs
- **THEN** its eight NVFP4 and MXFP8 GEMVs, `qsa_index_prep` and `qsa_index_select` are `generated`, every other op class is `planned`, and the source contains exactly those ten `__global__` functions

#### Scenario: Hybrid without NVFP4 experts
- **WHEN** a hybrid config maps its routed experts to MXFP8 and every other module to BF16
- **THEN** only `qsa_index_prep` and `qsa_index_select` are `generated`; with a 64-wide indexer head as well, every op class is `planned` and the source contains no `__global__` function

## ADDED Requirements

### Requirement: The QSA indexer prepares queries and compresses keys like the reference

`qsa_index_prep` SHALL, at `*pos_p`, Gemma-RMSNorm each index-query head with the shared weight (`x·rsqrt(mean x² + eps)·(1 + w)`, to bf16) and apply NeoX RoPE to its rotary dims (f32 angle, exact sin/cos). It SHALL put the raw key in ring slot pos % R. When pos completes a group, it SHALL write the f32 mean of the group's R raw keys (to bf16, normalized with the key weight, rotated at the group's first position) to `comp[pos / R]`.

#### Scenario: First and last positions
- **WHEN** positions 0 to 7 and 262,136 to 262,143 run in order
- **THEN** the four compressed groups equal the CPU reference bitwise and every query is within one bf16 rounding of it

### Requirement: The QSA indexer selects the best groups exactly

`qsa_index_select(q, comp, pos_p, scores, counter, selected)` SHALL score each eligible group, g < min((pos + 1) / R, max groups), as `Σ_h relu(q_h·k_g)/√head_dim`. The last CTA to finish SHALL reset the counter and select the best min(group budget, eligible) groups by score order (NaN above every number, -0 equal to +0), an exact tie going to the lower id. It SHALL write R positions per group in that order, then the trailing tokens of the incomplete group, then -1 up to the width.

#### Scenario: Ties at the threshold
- **WHEN** the key of the 512th-best group is copied into its neighbours by id at 32K and 262K contexts
- **THEN** the lower ids win the remaining slots, exactly as a stable descending sort of the same scores

#### Scenario: Short contexts
- **WHEN** the context is 1 or 5 tokens
- **THEN** the selection is position 0, or group 0's four positions and position 4, padded with -1
