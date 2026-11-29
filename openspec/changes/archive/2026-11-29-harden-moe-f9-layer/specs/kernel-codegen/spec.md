## MODIFIED Requirements

### Requirement: A mixed MoE layer runs in two launches after the router

For a `MixedFused` layer, each launch SHALL put its routed NVFP4 CTAs before its shared MXFP8 CTAs. `moe_mixed_gate_up` SHALL write `act[s][r] = bf16(silu(g)·u)` from unrounded sums, routed warps owning a (gate, up) tile pair of one slot and split, plus `sg = sigmoid(x·g)`. `moe_mixed_down` SHALL write `out[h] = bf16(Σ_{s<k} w_s·y_s[h] + sg·y_sh[h])` from unrounded rows. Each reduce SHALL be done by the last arrival, in a fixed order, and SHALL reset its counter.

#### Scenario: Flash Next layer
- **WHEN** the router, `moe_mixed_gate_up` and `moe_mixed_down` run for Flash Next
- **THEN** the activations match f64 from the input, the output matches f64 from the GPU's activations, every counter is 0, and a repeat launch is bitwise equal

#### Scenario: No arrival waits
- **WHEN** a warp or CTA arrives at a tile counter
- **THEN** it never waits for another, so the grids (206 and 470 CTAs for Flash Next) need no co-residency cap

## ADDED Requirements

### Requirement: The F9 epilogues keep finite tails and the shared row's range

SiLU·up in both F9 gate/up epilogues SHALL use the stable form: e = exp(-|g|), then g/(1+e)·u for g ≥ 0 and g·e/(1+e)·u for g < 0. A routed f32 result that is NaN or below the f32 normal range, for g < 0 and u ≠ 0, SHALL be redone in f64. The shared expert's f64 gate/up sums SHALL be narrowed to f32 only while both are below 2^100. Its down rows SHALL stay f64 in the workspace, gated and added in f64 when 2^100 or more.

#### Scenario: Stated tails
- **WHEN** a slot's gate sum is -96 and its up sum 2^20, or the shared down row sums to 2^128 with gate 0.5 and every routed activation 0
- **THEN** the activation is about -2.0e-34 (f64 within 1/256, not -0), and the output is the finite BF16 2^127
