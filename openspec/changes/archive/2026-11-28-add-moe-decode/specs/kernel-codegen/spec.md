## MODIFIED Requirements

### Requirement: Hybrid plans generate no kernels until their op classes exist

For a hybrid plan, code generation SHALL emit source only for op classes whose kernel exists: the
NVFP4 GEMVs that tile, the MXFP8 GEMVs, `moe_router` in place of `router` when planned,
`silu_mul` and `moe_combine` in place of `moe_route_topk` for a composed MoE layer, and the QSA
indexer (two kernels in place of `qsa_indexer_score_topk`) when the plan has `qsa_indexer`. Every
other op class SHALL be listed as `planned` with no source. Its cache key SHALL include the plan.

#### Scenario: Flash Next emit
- **WHEN** `sparkforge emit configs/qwen3.8-flash-next-nvfp4.json` runs
- **THEN** its eight GEMVs, `moe_router`, `silu_mul`, `moe_combine`, `qsa_index_prep` and `qsa_index_select` are `generated`, every other op class is `planned`, and the source contains exactly those thirteen `__global__` functions

#### Scenario: Hybrid without NVFP4 experts
- **WHEN** a hybrid config maps its routed experts to MXFP8 and every other module to BF16
- **THEN** only `moe_router`, `qsa_index_prep` and `qsa_index_select` are `generated`; with top-33 routing and a 64-wide indexer head as well, every op class is `planned` and the source contains no `__global__` function

## ADDED Requirements

### Requirement: The MoE router selects the top-k exactly

`moe_router(W, x, logits, counter, ids, weights)` SHALL compute each expert's logit as an f32 sum, one warp per expert. The last CTA SHALL reset the counter and rank the logits by a key of logit order (NaN above every number, -0 equal to +0) and inverted expert id, so an exact tie goes to the lower id. It SHALL write the top-k ids in rank order, and weights `exp(l - max)` over the sum for the selected (renormalized) or all experts.

#### Scenario: Ties at the boundary
- **WHEN** the k-th expert's router row is copied into its neighbours by id
- **THEN** the lower ids take the remaining slots, as a stable descending sort of the same logits does

### Requirement: A BF16 MoE layer runs in two launches after the router

For a `Bf16Fused` layer, `moe_gate_up` SHALL write `act[s][r] = bf16(silu(g)·u)` from the f32 gate and up sums of expert `ids[s]`'s rows r and I + r, one warp per (r, s). `moe_down` SHALL write `y[h] = bf16(Σ_s w_s·(Wd[ids[s]][h]·act[s]))`, one warp per output row, with the slots summed in order in f32.

#### Scenario: Qwen3-30B-A3B layer
- **WHEN** the router, `moe_gate_up` and `moe_down` run for Qwen3-30B-A3B
- **THEN** the activations match f64 from the input and the output matches f64 from the GPU's activations

### Requirement: A composed MoE layer combines the routed and shared experts

For a `Composed` layer, `silu_mul` SHALL process every slot (grid y = slots), and `moe_combine` SHALL write `out[h] = bf16(Σ_{s<k} w_s·y[s][h] + sigmoid(x·g)·y[k][h])` in f32, with the slots in order and the gate dot computed by every block in the same order.

#### Scenario: Flash Next layer
- **WHEN** the router, the routed NVFP4 and shared MXFP8 GEMVs, `silu_mul` and `moe_combine` run for Flash Next
- **THEN** each stage matches f64 from the GPU's previous stage
