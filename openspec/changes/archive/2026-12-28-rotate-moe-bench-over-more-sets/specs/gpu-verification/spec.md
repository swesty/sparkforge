# gpu-verification

## MODIFIED Requirements

### Requirement: The MoE layer bench reads its weights from DRAM

With `--bench` the MoE layer SHALL be timed over rotating, disjoint expert sets: each set routed by its own router copy to the same slots and weights, with its own copy of the experts' bytes and of the shared expert. There SHALL be at least 16 sets, and enough to rotate 3 × L2, when the experts allow it. A rotation under 3 × L2 SHALL be marked L2-resident, and the decode estimate SHALL not use it. A rotation of 3 × L2 or more over fewer than 16 sets SHALL say that some weights may stay in L2.

#### Scenario: Top-1 routing
- **WHEN** `verify --bench` runs for Qwen3-30B-A3B with top-1 routing
- **THEN** the layer is timed over 16 expert sets of 10.0 MB

#### Scenario: Flash Next
- **WHEN** `verify --bench` runs for Flash Next, whose layer reads 35.3 MB, so 3 sets already make 3 × L2
- **THEN** the `moe layer` and `moe layer pdl` rows are timed over 16 expert sets

#### Scenario: Too few experts to rotate
- **WHEN** `verify --bench` runs for a 4-expert top-1 variant
- **THEN** the layer row is marked L2-resident and has no time for the estimate
