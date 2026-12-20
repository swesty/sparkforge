## ADDED Requirements

### Requirement: Width variants are checked against f64

For every generated width variant, `verify` SHALL give each of the M rows its own seeded input and check every row
against the f64 reference with the existing tolerance. A failure SHALL name the kernel, the width and the row. A width
variant that is `planned` SHALL be listed as skipped.

#### Scenario: Flash Next at width 5
- **WHEN** `verify` runs for `configs/qwen3.8-flash-next-nvfp4.json` with `--verify-rows 5`
- **THEN** every `_m5` dense GEMV, `moe_router_m5` and the width-5 MoE layer are checked against f64, and the report shows the width beside each name

### Requirement: Width variants match M = 1 bitwise per row

For every generated width variant, `verify` SHALL check every row bitwise against the M = 1 kernel run on that row
alone, once with distinct rows and once with all M rows equal to row 0, so rows that interact cannot pass by
coincidence. A mismatch SHALL fail the check and name the kernel, the width and the row.

#### Scenario: A row that leaks
- **WHEN** a width-8 kernel adds any part of row 3's activations into row 2's output
- **THEN** the bitwise row check fails for row 2 at width 8, even if row 2 is within the f64 tolerance

### Requirement: The verify MoE layer is checked across its distinct-expert range

`verify` SHALL check the width-M MoE layer with at least these routings:

- all rows routed to the same experts (U equal to the experts per token);
- no expert shared across rows (U = U_max);
- one case from recorded Flash Next routes.

For each routing the check SHALL compare every row's output bitwise with the M = 1 layer, and SHALL check that work
past U wrote nothing, by filling its outputs with sentinels first.

#### Scenario: Recorded routes
- **WHEN** the width-5 layer runs on five recorded decode positions whose routes give U = 33 at some layer
- **THEN** each row's output equals its M = 1 output bitwise, and the sentinel outputs are unchanged

### Requirement: Width variants are timed against M = 1 in the same session

With `--bench`, each width variant SHALL be timed with the same DRAM-rotation rule as its M = 1 kernel. Its weight
GB/s SHALL be reported beside the M = 1 GB/s measured in the same session, as a percentage.

- The width-M MoE layer SHALL report bytes as U × the bytes of one expert, plus the shared expert, for the U of each
  routing it times.
- The report SHALL include a per-step estimate for each verify width, summing the width variants the way the M = 1
  estimate sums its kernels.

#### Scenario: Dense GEMV at width 5
- **WHEN** `verify --bench --verify-rows 5` runs for Flash Next on a GB10
- **THEN** `gemv_lm_head_m5` reports its GB/s and its percentage of `gemv_lm_head` from the same run

#### Scenario: Per-step estimate
- **WHEN** `verify --bench --verify-rows 5,8` runs for Flash Next on a GB10
- **THEN** the report prints a width-5 and a width-8 step estimate, each with the U it assumed for the MoE layers
