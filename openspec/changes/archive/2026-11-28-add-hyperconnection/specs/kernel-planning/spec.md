## ADDED Requirements

### Requirement: HyperConnection mixers run as two kernels

Each BF16 HyperConnection mixer SHALL be planned as two kernels with 8 warps per block. The down kernel (`hc_down_inject`, or `hc_down_final` for the mixer with no injection rows) SHALL have a grid of (ceil(N/8), streams), a workspace of streams x N f32 values and one u32 counter per row block. The up kernel (`hc_up`) SHALL have one output per warp and a grid of ceil(hidden/8).

#### Scenario: Flash Next mixers
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `hc_down_inject` (N 324) has grid (41, 4, 1), a 5,184-byte workspace and 164 bytes of counters, `hc_down_final` (N 320) has grid (40, 4, 1), and `hc_up` has grid (320, 1, 1)

### Requirement: A HyperConnection kernel is planned only for shapes it compiles

A HyperConnection kernel SHALL get its plan only when the shape meets its preconditions: for the down kernels, hidden a multiple of 256, a stream within 48 KB of static shared memory, and at most `streams` injection rows; for the up kernel, lowrank a multiple of 8 and at most 512. Otherwise that kernel SHALL stay `planned` with no source.

#### Scenario: Shapes the kernels cannot compile
- **WHEN** the Flash Next config sets `hc_lowrank` to 520, or `hidden_size` to 2688 or 65536
- **THEN** `hc_up` (for 520), or both down kernels (for 2688 and 65536), get no HyperConnection plan and stay `planned` with no source, while the other kernels are still generated

#### Scenario: A rank only the down kernels take
- **WHEN** the Flash Next config sets `hc_lowrank` to 321
- **THEN** both down kernels (325 and 321 rows) are generated and verified, and `hc_up` stays planned

### Requirement: The mixer's combine and norm are part of its down kernel

The planner SHALL NOT emit separate op classes for the HyperConnection combine and grouped RMSNorm. Each down op class SHALL instead count 4 bytes per residual element per instance for reading and writing the residual state, so the decode budget is the same.

#### Scenario: Flash Next HyperConnection bytes
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** there is no `hc_combine_norm` or `hc_final_norm` op class, and the HyperConnection group reads 1,283.2 MB per token, as before

## MODIFIED Requirements

### Requirement: Hybrid models are planned as one op per distinct kernel

For a hybrid model the planner SHALL emit one op class per distinct shape and format, each with its
shape, weight format, instances per decode token and bytes per token, instead of one entry per
layer. Layers of one module class in different formats SHALL be separate op classes, each counted
at its own size, and projections SHALL fuse only where their formats match. Prefill tiles SHALL NOT
be planned for hybrid models yet.

#### Scenario: One layer in a different format
- **WHEN** layer 0's `in_proj_qkv` is BF16 and the other 35 are MXFP8
- **THEN** `gdn_in_proj_qkv` is MXFP8 ×35 and `gdn_in_proj_qkv_bf16` is BF16 ×1, `gdn_in_proj_z`, `gdn_in_proj_a` and `gdn_in_proj_b` are MXFP8 ×36, and `qsa_in_proj` still fuses

#### Scenario: Shared expert up projection left in BF16
- **WHEN** the 48 shared-expert `up_proj` entries are removed from the map
- **THEN** `shared_gate` (MXFP8 ×48) and `shared_up` (BF16 ×48) replace `shared_gate_up`, and both budgets grow by 76,185,600 bytes

#### Scenario: Flash Next op classes
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** 26 uniquely named op classes cover HyperConnection, Gated DeltaNet, sparse attention, MoE, PLE and `lm_head`, for example `gdn_in_proj` MXFP8 N=16480 K=2560 ×36, `qsa_in_proj` N=13952 K=2560 ×12 and `hc_down_inject` N=324 K=10240 ×96, and the decode bytes per token are 7.338 GB context-free
