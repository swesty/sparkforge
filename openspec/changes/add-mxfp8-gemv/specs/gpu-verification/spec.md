## ADDED Requirements

### Requirement: MXFP8 GEMVs are checked against an independent reference

Each generated MXFP8 GEMV SHALL be checked on checkpoint-format bytes: E4M3 weights uniform over the non-NaN values and UE8M0 scales over 2^-6 to 2^1, with the bytes 0x00 and 0x01 at fixed positions, against an f64 reference that decodes both with decoders of its own. A second launch SHALL put a BF16-max activation (about 3.39e38) at K 0 with zero elsewhere and give one row weight 448 and scale 2^-120 at K 0; that row's output SHALL be finite and within the tolerance.

#### Scenario: Flash Next MXFP8 GEMVs
- **WHEN** `verify` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** `gemv_gdn_in_proj`, `gemv_gdn_out_proj`, `gemv_qsa_in_proj`, `gemv_qsa_o_proj`, `gemv_shared_gate_up` and `gemv_shared_down` pass below 1/64, each reporting its BF16-max row finite

### Requirement: MXFP8 GEMVs are timed over at least eight weight copies

With `--bench`, an MXFP8 GEMV SHALL rotate through max(8, ceil(3 x L2 / bytes)) weight copies, where bytes counts weights and scales, and SHALL report GB/s over those bytes.

#### Scenario: Fused GDN projection
- **WHEN** `verify --bench` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** `gemv_gdn_in_proj` (43.5 MB) rotates 8 copies and reports at least 225 GB/s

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
- **THEN** `gemv_expert_gate_up` and `gemv_expert_down` are checked with 10 slots each, the six MXFP8 GEMVs are checked, and every other op class is listed as skipped

### Requirement: Verification refuses a model with no generated kernels

`sparkforge verify` MUST fail with a message naming the model when its plan generates no kernels,
rather than reporting an empty pass, and MUST do so before creating a CUDA context.

#### Scenario: Flash Next verify
- **WHEN** `sparkforge verify` runs on a Flash Next config whose routed experts are MXFP8 and whose other modules are all BF16, so no op class has a kernel
- **THEN** it fails stating that no kernels are generated for this model yet

#### Scenario: Host without a GPU
- **WHEN** the same command runs on a host where CUDA cannot initialize
- **THEN** it reports the same planned-only error instead of a CUDA failure
