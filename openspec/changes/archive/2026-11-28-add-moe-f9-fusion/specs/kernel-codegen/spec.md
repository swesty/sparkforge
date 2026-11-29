## MODIFIED Requirements

### Requirement: Hybrid plans generate no kernels until their op classes exist

For a hybrid plan, code generation SHALL emit source only for kernels that exist: NVFP4 GEMVs that
tile, MXFP8 GEMVs, HyperConnection mixer kernels, `moe_router` (for `router`), the MoE layer's
kernels (for `moe_route_topk`: `moe_mixed_gate_up` and `moe_mixed_down`, or the composed layer's
`silu_mul` and `moe_combine`), and the QSA indexer's two kernels (for `qsa_indexer_score_topk`),
each when planned. Every other op class SHALL be `planned` with no source. Its cache key SHALL
include the plan.

#### Scenario: Flash Next emit
- **WHEN** `sparkforge emit configs/qwen3.8-flash-next-nvfp4.json` runs
- **THEN** its eight GEMVs, `gemv_hc_down_inject`, `gemv_hc_down_final`, `gemv_hc_up`, `moe_router`, `moe_mixed_gate_up`, `moe_mixed_down`, `qsa_index_prep` and `qsa_index_select` are `generated`, every other op class is `planned`, and the source contains exactly those sixteen `__global__` functions

#### Scenario: Hybrid without NVFP4 experts
- **WHEN** a hybrid config maps its routed experts to MXFP8 and every other module to BF16
- **THEN** the three HyperConnection kernels, `moe_router`, `qsa_index_prep` and `qsa_index_select` are `generated`; with top-33 routing and a 64-wide indexer head as well, only the three HyperConnection kernels are, and the source contains exactly those three `__global__` functions

### Requirement: A composed MoE layer combines the routed and shared experts

For a `Composed` layer, `silu_mul` SHALL process every slot (grid y = slots), and `moe_combine` SHALL write `out[h] = bf16(Σ_{s<k} w_s·y[s][h] + sigmoid(x·g)·y[k][h])` in f32, with the slots in order and the gate dot computed by every block in the same order.

#### Scenario: Flash Next layer
- **WHEN** the router, the routed NVFP4 and shared MXFP8 GEMVs, `silu_mul` and `moe_combine` run for Flash Next with expert width 672
- **THEN** each stage matches f64 from the GPU's previous stage

## ADDED Requirements

### Requirement: A mixed MoE layer runs in two launches after the router

For a `MixedFused` layer, each launch SHALL put its routed NVFP4 CTAs before its shared MXFP8 CTAs. `moe_mixed_gate_up` SHALL write `act[s][r] = bf16(silu(g)·u)` from unrounded f32 sums, routed warps owning a (gate, up) tile pair of one slot and split, plus `sg = sigmoid(x·g)`. `moe_mixed_down` SHALL write `out[h] = bf16(Σ_{s<k} w_s·y_s[h] + sg·y_sh[h])` from unrounded f32 rows. Each reduce SHALL be done by the last arrival, in a fixed order, and SHALL reset its counter.

#### Scenario: Flash Next layer
- **WHEN** the router, `moe_mixed_gate_up` and `moe_mixed_down` run for Flash Next
- **THEN** the activations match f64 from the input, the output matches f64 from the GPU's activations, every counter is 0, and a repeat launch is bitwise equal

#### Scenario: No arrival waits
- **WHEN** a warp or CTA arrives at a tile counter
- **THEN** it never waits for another, so the grids (206 and 470 CTAs for Flash Next) need no co-residency cap
