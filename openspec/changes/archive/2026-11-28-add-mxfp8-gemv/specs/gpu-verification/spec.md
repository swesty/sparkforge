## ADDED Requirements

### Requirement: MXFP8 GEMVs are checked against an independent reference

Each generated MXFP8 GEMV SHALL be checked on checkpoint-format bytes: E4M3 weights uniform over the non-NaN values and UE8M0 scales over 2^-6 to 2^1, including the scale bytes 0x00 and 0x01 (in a second launch when there is only one scale byte), against an f64 reference that decodes both with decoders of its own.

#### Scenario: Flash Next MXFP8 GEMVs
- **WHEN** `verify` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** `gemv_gdn_in_proj`, `gemv_gdn_out_proj`, `gemv_qsa_in_proj`, `gemv_qsa_o_proj`, `gemv_shared_gate_up` and `gemv_shared_down` pass below 1/64

#### Scenario: One scale byte
- **WHEN** an MXFP8 GEMV has N = 1 and K = 32
- **THEN** both edge scales are checked, in two launches

### Requirement: MXFP8 GEMVs are probed at the edges of the f32 range

Each generated MXFP8 GEMV SHALL be probed on row 0 with activations zero except where a probe sets them: every scenario of kernel-codegen "MXFP8 block scales are applied where f32 cannot overflow or flush early" that fits its K, and weight 1 with scale byte 0x01 against 3.39e38 (3.984375). A probe SHALL rewrite only row 0 in place, so it costs O(K) host memory. Outputs SHALL equal the reference exactly where BF16 represents it, and be within 1/256 otherwise.

#### Scenario: Flash Next probes
- **WHEN** `verify` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** every MXFP8 GEMV reports all twelve probes ok (every shape has K of at least 640)

#### Scenario: One scale block
- **WHEN** an MXFP8 GEMV has N = 1 and K = 32
- **THEN** the eleven probes that fit one scale block run on row 0

### Requirement: MXFP8 GEMVs are timed over at least eight weight copies

With `--bench`, an MXFP8 GEMV SHALL rotate through max(8, ceil(3 x L2 / bytes)) weight copies, at most 1,024, where bytes counts weights and scales, with scale bytes 121 to 128 repeating so every warp step reads scales on both sides of 1, and SHALL report GB/s over those bytes.

#### Scenario: Fused GDN projection
- **WHEN** `verify --bench` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** `gemv_gdn_in_proj` (43.5 MB) rotates 8 copies and reports at least 225 GB/s

#### Scenario: Launch-bound GEMV
- **WHEN** an MXFP8 GEMV is too small for 1,024 copies to reach 3 x L2 (N = 1, K = 32, for example)
- **THEN** it rotates 1,024 copies, and its row says it is L2-resident and launch-bound, not a DRAM figure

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
