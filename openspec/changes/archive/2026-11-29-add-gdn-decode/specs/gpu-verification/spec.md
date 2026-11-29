## ADDED Requirements

### Requirement: The GDN kernels are checked against the fork's decode path

`verify` SHALL check `gemv_gdn_in_proj` with the MXFP8 checks, reading q, k and v projections from the conv state, and its conv over three steps (two in place, one into a second slot whose source stays untouched). It SHALL run `gdn_recurrence` for 1,000 steps against an f64 reference, check every step's output, and report the state drift after steps 1, 10, 100 and 1,000.

#### Scenario: Flash Next GDN
- **WHEN** `verify` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** both GDN kernels pass below 1/64, the conv state shift is exact, and the drift after 1,000 steps is reported

### Requirement: The GDN recurrence check cannot pass on a partial or misaligned run

Every sampled state drift SHALL count toward the `gdn_recurrence` pass, not only the last. Each step's input row SHALL be packed 16-byte aligned. Three single steps SHALL start from crafted states (2^126 under a strong decay, a large term the update cancels beside a small one it keeps, and 2^80) and match the reference. A plan with a GDN layer whose `gdn_recurrence` kernel is missing SHALL fail `verify`.

#### Scenario: An early state error fails the check
- **WHEN** the drift after step 1 exceeds 1/64 but the outputs and the drift after step 1,000 are within it
- **THEN** the `gdn_recurrence` row fails

#### Scenario: Crafted states
- **WHEN** the single steps run from a 2^126 state with `a = 64`, from a row of 2^24 and 2^-4 whose 2^24 term the update cancels, and from a 2^80 state
- **THEN** each output and state is finite and within 1/64 of the reference, including the nonzero output that the small term and the large outputs give

#### Scenario: A missing recurrence kernel
- **WHEN** the plan has a Gated DeltaNet layer but `gdn_recurrence` is not a generated, loaded kernel
- **THEN** `verify` fails with an error naming `gdn_recurrence`

### Requirement: The GDN recurrence is timed against 35 µs

With `--bench`, `gdn_recurrence` SHALL be timed in place over max(8, ceil(3 x L2 / state bytes)) rotated states, and its row SHALL state the 35 µs budget per layer.

#### Scenario: Flash Next recurrence time
- **WHEN** `verify --bench` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** `gdn_recurrence` reports its time over 24 states beside a 35 µs budget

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
- **THEN** `gemv_expert_gate_up` and `gemv_expert_down` are checked with 10 slots each, the six MXFP8 GEMVs, the MoE kernels, the QSA indexer kernels, the three HyperConnection kernels and the two Gated DeltaNet kernels are checked, and every other op class is listed as skipped
