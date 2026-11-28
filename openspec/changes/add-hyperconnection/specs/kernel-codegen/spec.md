## ADDED Requirements

### Requirement: The HyperConnection down kernel combines, normalizes and projects

The down kernel SHALL take `W_down, W_inject, state, block_output, injection, norm_weight, state_out, normalized, y, partial, count`, all 16-byte aligned. Stream s SHALL be combined as bf16(state[s] + 2 sigmoid(injection[s] / streams) x block_output), or left as the state with no block output, then normalized as bf16(c x rrms x (1 + w)) over that stream. Down rows SHALL be f32 dot products with the normalized streams (`W_down`, then `W_inject`), rounded once to BF16.

#### Scenario: Pending combine
- **WHEN** the down kernel runs with a block output, its injection logits and random state
- **THEN** the combined state, the normalized streams and the down rows match the f64 `GatedResidual` reference within 1/64

#### Scenario: First mixer
- **WHEN** the down kernel runs with no block output, while the block buffer it is not given holds NaN
- **THEN** it normalizes the state as given, the combined state it writes equals the state bit for bit (signed zeros included), and the outputs are finite

### Requirement: HyperConnection stream partials merge deterministically

The down kernel SHALL split K by stream. The last CTA of a row block to arrive SHALL sum the stream partials in stream order and reset its counter. The launcher SHALL zero the counters before the first launch and whenever their scratch is reassigned with unknown contents; after that, repeated launches need no clearing and give bitwise identical outputs.

#### Scenario: Replay
- **WHEN** the counters are zeroed over dirty scratch once, and the down kernel then runs on four inputs over them, and on the first input again over a NaN sentinel
- **THEN** the last output is bitwise identical to the first

### Requirement: The HyperConnection up kernel gates and averages the streams

The up kernel SHALL take `W_up, down, normalized, out`. It SHALL compute b = bf16((d / streams) sigmoid(d / streams)) for the first `lowrank` down outputs d, and output h = bf16(sum over streams s of sigmoid(bf16(W_up[s x hidden + h] . b)) x normalized[s x hidden + h] / streams), without writing the gate logits.

#### Scenario: Up from reference inputs
- **WHEN** the up kernel runs on the reference's BF16 down outputs and normalized streams
- **THEN** its 2,560 outputs match the f64 reference within 1/64

## MODIFIED Requirements

### Requirement: Hybrid plans generate no kernels until their op classes exist

For a hybrid plan, code generation SHALL emit source only for op classes whose kernel exists: the
NVFP4 decode GEMVs that tile, the MXFP8 decode GEMVs and the HyperConnection mixer kernels. Every
other op class SHALL be listed as `planned` with no source, because the dense kernels assume
full-head RoPE, dense attention and uniform weights. Its cache key SHALL include the plan, so two
hybrid plans never share an output directory.

#### Scenario: Flash Next emit
- **WHEN** `sparkforge emit configs/qwen3.8-flash-next-nvfp4.json` runs
- **THEN** `gemv_hc_down_inject`, `gemv_hc_down_final`, `gemv_hc_up`, `gemv_gdn_in_proj`, `gemv_gdn_out_proj`, `gemv_qsa_in_proj`, `gemv_qsa_o_proj`, `gemv_expert_gate_up`, `gemv_expert_down`, `gemv_shared_gate_up` and `gemv_shared_down` are `generated`, every other op class is `planned`, and the source contains exactly those eleven `__global__` functions

#### Scenario: Hybrid without NVFP4 experts
- **WHEN** a hybrid config maps its routed experts to MXFP8 and every other module to BF16
- **THEN** only the three HyperConnection kernels are `generated`, and the source contains exactly those three `__global__` functions
