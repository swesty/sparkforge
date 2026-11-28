## MODIFIED Requirements

### Requirement: The MoE router and layer are checked exactly and stage by stage

`verify` SHALL check `moe_router` with exact ties planted at the top-k boundary and the top, under both normalizations (the other compiled in a second engine): ids exactly equal to the reference ranking of the GPU's logits, weights and logits within tolerance, and a repeat launch agreeing. It SHALL run the whole MoE layer and compare each stage it writes to memory with f64 from the GPU's previous stage. `--bench` SHALL time the layer, router included.

#### Scenario: Both MoE models on GB10
- **WHEN** `verify --bench` runs for Qwen3-30B-A3B and Flash Next on spark-5
- **THEN** the router ids are exact; Qwen3-30B-A3B's 3-launch layer takes 322.2 µs and Flash Next's 3-launch F9 layer about 143 µs (main's 7-launch layer about 161 µs in the same session), every stage within 3.1e-3

#### Scenario: Mutations are caught
- **WHEN** ties go to the higher id, `moe_down` ignores the weights, `moe_gate_up` swaps gate and up, or `moe_combine` ignores the shared gate
- **THEN** `verify` fails

## ADDED Requirements

### Requirement: The F9 layer is checked per slot group, routed alone, and on repeat

For a `MixedFused` layer `verify` SHALL score the routed and shared activations separately and check the output twice: as run, and with the shared gate at sigmoid 0 (the routed sum alone). Counters SHALL be 0 after every launch, and a repeat launch over sentinels SHALL be bitwise equal. With `--bench`, the output SHALL be set to sentinels before timing; afterwards it SHALL match and the counters SHALL be 0.

#### Scenario: F9 mutations are caught
- **WHEN** either F9 kernel skips its counter reset, swaps gate and up (routed or shared), drops a split from its reduce, ignores the routing weights or the shared gate, or drops the shared rows
- **THEN** `verify` fails
