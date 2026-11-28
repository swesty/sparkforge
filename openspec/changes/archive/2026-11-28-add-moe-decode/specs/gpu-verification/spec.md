## MODIFIED Requirements

### Requirement: Timings measure DRAM, not L2

With `--bench`, each GEMV SHALL be timed rotating through weight copies of at least 3x the 24 MB L2; GB/s SHALL be weight bytes over kernel time. Attention SHALL be timed at the planned context. The report SHALL include a per-token estimate of isolated kernel times per layer (per active expert, once for a grouped GEMV, or a timed `moe layer` for the layer's MoE) plus `lm_head`, omitted when a required kernel wasn't generated.

#### Scenario: BF16 GEMV bandwidth
- **WHEN** `verify --bench` runs for Llama 3.1 8B on a GB10
- **THEN** `gemv_lm_head` (1.05 GB of weights) reports about 245-251 GB/s

#### Scenario: NVFP4 per-token estimate
- **WHEN** `verify --bench` runs for Qwen3-30B-A3B with NVFP4 weights on a GB10
- **THEN** the report includes a per-token estimate that counts `gemv_expert_gate_up` and `gemv_expert_down` once per layer

#### Scenario: Shared expert without a fitting activation kernel
- **WHEN** a MoE plan's shared expert is 4096 wide while `silu_mul` is generated at the routed width of 768
- **THEN** the report omits the per-token estimate even when both shared GEMVs were timed

#### Scenario: Fused MoE layer
- **WHEN** `verify --bench` runs for Qwen3-30B-A3B in BF16 on spark-5
- **THEN** the estimate uses the 324.8 µs layer (41.07 ms, 24.3 tok/s at 32K) and also prints 42.45 ms (23.6 tok/s) from the per-expert kernels

## ADDED Requirements

### Requirement: The MoE router and layer are checked exactly and stage by stage

`verify` SHALL check `moe_router` with exact ties planted at the top-k boundary and the top, under both normalizations (the other compiled in a second engine): ids exactly equal to the reference ranking of the GPU's logits, weights and logits within tolerance, and a repeat launch agreeing. It SHALL run the whole MoE layer and compare each stage with f64 from the GPU's previous stage. `--bench` SHALL time the layer, router included.

#### Scenario: Both MoE models on GB10
- **WHEN** `verify --bench` runs for Qwen3-30B-A3B and Flash Next on spark-5
- **THEN** the router ids are exact; Qwen3-30B-A3B's 3-launch layer takes 324.8 µs and Flash Next's 7-launch layer 161.7 µs, every stage within 2.7e-3

#### Scenario: Mutations are caught
- **WHEN** ties go to the higher id, `moe_down` ignores the weights, `moe_gate_up` swaps gate and up, or `moe_combine` ignores the shared gate
- **THEN** `verify` fails
