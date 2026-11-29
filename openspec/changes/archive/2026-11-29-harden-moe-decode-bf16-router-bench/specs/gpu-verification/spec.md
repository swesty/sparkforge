## MODIFIED Requirements

### Requirement: The MoE router and layer are checked exactly and stage by stage

`verify` SHALL check `moe_router` with exact ties planted at the top-k boundary and the top, under both normalizations (the other compiled in a second engine): ids exactly equal to the reference ranking of the GPU's logits, weights and logits within tolerance, in two launches: x, then -x with the counter carried over. It SHALL run the whole MoE layer and compare each stage it writes to memory with f64 from the GPU's previous stage. `--bench` SHALL time the layer, router included.

#### Scenario: Both MoE models on GB10
- **WHEN** `verify --bench` runs for Qwen3-30B-A3B and Flash Next on spark-5
- **THEN** the router ids are exact; Qwen3-30B-A3B's 3-launch layer takes 322.2 µs and Flash Next's 3-launch F9 layer about 143 µs (main's 7-launch layer about 161 µs in the same session), every stage within 3.1e-3

#### Scenario: Mutations are caught
- **WHEN** ties go to the higher id, `moe_down` ignores the weights, `moe_gate_up` swaps gate and up, or `moe_combine` ignores the shared gate
- **THEN** `verify` fails

## ADDED Requirements

### Requirement: The router launches write over sentinels and reset their counter

Before each router launch `verify` SHALL set the logits, ids and weights to sentinels, and after each it SHALL require the counter to be 0.

#### Scenario: Lost counter reset
- **WHEN** `moe_router`'s last CTA does not reset the counter
- **THEN** `verify` fails, reporting the counter not reset

### Requirement: The MoE layer bench reads its weights from DRAM

With `--bench` the MoE layer SHALL be timed over rotating, disjoint expert sets: each set routed by its own router copy to the same slots and weights, with its own copy of the experts' bytes and of the shared expert. There SHALL be enough sets to rotate 3 × L2 when the experts allow it; otherwise the row SHALL say the timing is L2-resident, and the decode estimate SHALL not use it.

#### Scenario: Top-1 routing
- **WHEN** `verify --bench` runs for Qwen3-30B-A3B with top-1 routing
- **THEN** the layer is timed over 8 expert sets of 10.0 MB

#### Scenario: Too few experts to rotate
- **WHEN** `verify --bench` runs for a 4-expert top-1 variant
- **THEN** the layer row is marked L2-resident and has no time for the estimate

### Requirement: The BF16 down's reduce order is checked

For a `Bf16Fused` layer with at least two slots, `verify` SHALL run `moe_down` on a fixture whose slot 0 lane partials are ±2^30 and whose slot 1 contributes 1/8, and SHALL require BF16 1/8.

#### Scenario: Partials mixed across slots
- **WHEN** `moe_down` sums lane partials across slots before the warp reduce
- **THEN** `verify` fails, reporting the slot partials mixed
