## ADDED Requirements

### Requirement: HyperConnection kernels are checked against GatedResidual

Each generated HyperConnection kernel SHALL be checked against an f64 reference of the fork's `GatedResidual` that rounds to BF16 where it does: the down kernel with and without a pending combine (combined state, normalized streams and down rows), and the up kernel from the reference's BF16 down outputs and normalized streams.

#### Scenario: Flash Next HyperConnection
- **WHEN** `verify` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** `gemv_hc_down_inject`, `gemv_hc_down_final` and `gemv_hc_up` pass below 1/64, and both down kernels report a bitwise identical replay

### Requirement: A HyperConnection mixer is timed against its budget

With `--bench`, each HyperConnection kernel SHALL be timed over max(8, ceil(3 x L2 / bytes)) rotated weight copies, and a whole mixer, `gemv_hc_down_inject` then `gemv_hc_up` back to back, SHALL be reported as `hc_mixer` together with its budget of 1.15 x weight bytes / 245 GB/s.

#### Scenario: Flash Next mixer
- **WHEN** `verify --bench` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** `hc_mixer` reports its time beside a budget of 61.9 µs

## MODIFIED Requirements

### Requirement: Each generated kernel is exercised where it is most likely to break

Verification SHALL check: `rmsnorm` on 4 rows; `rope_kv_append` at positions 1, 4095, 32767 and
`max_position_embeddings - 1` (those below the maximum); decode attention at sequence lengths 1, 37,
1000 and the planned context; `silu_mul`; `residual_add`; `embed_gather` (bitwise rows);
`argmax_advance` (planted ties and NaNs, the recorded token and the advanced position); and every
generated GEMV. Kernels whose status is `planned` SHALL be listed as skipped rather than silently
omitted.

#### Scenario: NVFP4 plan
- **WHEN** `verify` runs for Qwen3-30B-A3B with NVFP4 weights
- **THEN** the four NVFP4 GEMVs are checked, and no GEMV appears in the "not generated yet (skipped)" list

#### Scenario: Flash Next plan
- **WHEN** `verify` runs for `configs/qwen3.8-flash-next-nvfp4.json`
- **THEN** `gemv_expert_gate_up` and `gemv_expert_down` are checked with 10 slots each, the six MXFP8 GEMVs, the MoE kernels, the QSA indexer kernels and the three HyperConnection kernels are checked, and every other op class is listed as skipped

### Requirement: Verification refuses a model with no generated kernels

`sparkforge verify` MUST fail with a message naming the model when its plan generates no kernels,
rather than reporting an empty pass, and MUST do so before creating a CUDA context.

#### Scenario: Flash Next verify
- **WHEN** the refusal check is given a Flash Next manifest whose entries are all `planned` (every valid hybrid config now generates its HyperConnection kernels)
- **THEN** it fails stating that no kernels are generated for this model yet

#### Scenario: Host without a GPU
- **WHEN** the same command runs on a host where CUDA cannot initialize
- **THEN** it reports the same planned-only error instead of a CUDA failure
