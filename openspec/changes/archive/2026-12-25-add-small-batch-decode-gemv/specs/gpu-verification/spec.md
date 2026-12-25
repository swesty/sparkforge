## ADDED Requirements

### Requirement: Width variants are checked against f64

For every generated width variant, `verify` SHALL give each of the M rows its own seeded input and check every row
against the f64 reference with the existing tolerance. A failure SHALL name the kernel, the width and the row. A width
variant that is `planned` SHALL be listed as skipped.

#### Scenario: Flash Next at width 5
- **WHEN** `verify` runs for `configs/qwen3.8-flash-next-nvfp4.json` with `--verify-rows 5`
- **THEN** every generated `_m5` dense GEMV, `moe_router_m5` and the width-5 MoE layer are checked against f64, and the report shows the width beside each name

### Requirement: Width variants match M = 1 bitwise per row

For every generated width variant, `verify` SHALL check every row bitwise against the M = 1 kernel run on that row
alone, once with distinct rows and once with all M rows equal to row 0, so rows that interact cannot pass by
coincidence. A mismatch SHALL fail the check and name the kernel, the width and the row.

#### Scenario: A row that leaks
- **WHEN** a width-8 kernel adds any part of row 3's activations into row 2's output
- **THEN** the bitwise row check fails for row 2 at width 8, even if row 2 is within the f64 tolerance

### Requirement: The GDN conv rows are checked against chained M = 1 launches

For the conv channels of `gemv_gdn_in_proj_m<M>`, the M = 1 reference SHALL be M launches run in order, each fed the
conv state the previous one wrote. Every conv state block the variant writes SHALL also be compared bitwise with the
state the matching launch wrote.

#### Scenario: Conv state written per token
- **WHEN** `gemv_gdn_in_proj_m5` writes a state block for row 3 that differs from the state the fourth chained M = 1 launch wrote
- **THEN** the check fails and names the kernel, width 5 and row 3

### Requirement: The verify MoE layer is checked across its distinct-expert range

`verify` SHALL check the width-M MoE layer with at least these routings:

- all rows routed to the same experts (U equal to the experts per token);
- rows reaching U_max: no expert shared when the layer has at least M x top-k experts, otherwise every expert;
- one case from recorded Flash Next routes.

For each routing the check SHALL compare every row's output bitwise with the M = 1 layer, and SHALL check that work
past U wrote nothing, by filling its outputs with sentinels first.

#### Scenario: Recorded routes
- **WHEN** the width-5 layer runs on five recorded decode positions whose routes give U = 33 at some layer
- **THEN** each row's output equals its M = 1 output bitwise, and the sentinel outputs are unchanged

#### Scenario: Capped U_max
- **WHEN** the width-8 layer has 64 experts and selects 10 per row
- **THEN** its U_max routing reaches 64 distinct experts over 80 selections

### Requirement: Width variants are timed against M = 1 in the same session

With `--bench`, each generated width variant SHALL be timed with the same DRAM-rotation rule as its M = 1 kernel.
Its weight GB/s SHALL be reported beside the M = 1 GB/s measured in the same session, as a percentage.

The width-M MoE layer SHALL report bytes as U × the bytes of one expert, plus the shared expert, for the U of each
routing it times.

#### Scenario: Dense GEMV at width 5
- **WHEN** `verify --bench --verify-rows 5` runs for Flash Next on a GB10
- **THEN** `gemv_lm_head_m5` reports its GB/s and its percentage of `gemv_lm_head` from the same run

### Requirement: The verify-step estimate sums only generated kernel classes

With `--bench`, the report SHALL include a per-step estimate for each verify width. Both its width side and its M = 1
side SHALL sum only the kernel classes that have a generated variant at that width, and the estimate SHALL state how
many classes it sums. A `planned` variant SHALL NOT be timed; it is listed as skipped.

#### Scenario: Default storage at width 5
- **WHEN** `verify --bench --verify-rows 5` runs for Flash Next with the default `auto` storage
- **THEN** `gemv_hc_down_inject_m5` and `gemv_hc_down_final_m5` are listed as skipped and not timed, and the width-5
  estimate sums 9 kernel classes, not 11

#### Scenario: Per-step estimate
- **WHEN** `verify --bench --verify-rows 5,8` runs for Flash Next on a GB10
- **THEN** the report prints a width-5 and a width-8 step estimate, each with the U it assumed for the MoE layers

### Requirement: A width row records its occupancy

The row of each generated BF16, MXFP8 or 12-bit width variant SHALL record the kernel's registers per thread and CTAs
per SM as NVRTC compiled it. A 12-bit row SHALL also say whether its CTAs per SM match what the plan assumed. A planned
variant records no registers or occupancy.

#### Scenario: 12-bit lm_head at width 4
- **WHEN** `verify --bf16-storage bf12 --verify-rows 4` runs for Flash Next on a GB10
- **THEN** the `gemv_lm_head_m4` row states its registers and CTAs per SM and whether they match the plan's

### Requirement: A 12-bit width variant is timed over its packed bytes

With `--bench`, a generated width variant of a linear stored in the 12-bit form SHALL report GB/s over its packed
bytes, beside the 12-bit M = 1 kernel's GB/s from the same session.

#### Scenario: 12-bit lm_head at width 5
- **WHEN** `verify --bench --bf16-storage bf12 --verify-rows 5` runs for Flash Next on a GB10
- **THEN** `gemv_lm_head_m5` reports GB/s over the packed bytes and its percentage of the 12-bit `gemv_lm_head` from the same run
