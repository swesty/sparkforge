## MODIFIED Requirements

### Requirement: The verify-step estimate sums only generated kernel classes

With `--bench`, the report SHALL include a per-step estimate for each verify width. Both its width side and its M = 1
side SHALL sum only the kernel classes that have a generated variant at that width, and the estimate SHALL state how
many classes it sums. A `planned` variant SHALL NOT be timed; it is listed as skipped.

#### Scenario: Default storage at width 5
- **WHEN** `verify --bench --verify-rows 5` runs for Flash Next with the default `auto` storage
- **THEN** `gemv_hc_down_inject_m5` and `gemv_hc_down_final_m5` are timed, and the width-5 estimate sums 11 kernel
  classes, as it does with `--bf16-storage checkpoint`

#### Scenario: A planned class is left out
- **WHEN** a kernel class's width-5 variant is `planned`
- **THEN** it is listed as skipped and not timed, and the width-5 estimate sums one class fewer and says so

#### Scenario: Per-step estimate
- **WHEN** `verify --bench --verify-rows 5,8` runs for Flash Next on a GB10
- **THEN** the report prints a width-5 and a width-8 step estimate, each with the U it assumed for the MoE layers

### Requirement: A width row records its occupancy

The row of each generated BF16, MXFP8 or 12-bit width variant SHALL record the kernel's registers per thread and CTAs
per SM as NVRTC compiled it. A 12-bit GEMV row SHALL also say whether its CTAs per SM match what the plan assumed. A
HyperConnection down width row SHALL record its registers and CTAs per SM, with no plan comparison. A planned variant
records no registers or occupancy.

#### Scenario: 12-bit lm_head at width 4
- **WHEN** `verify --bf16-storage bf12 --verify-rows 4` runs for Flash Next on a GB10
- **THEN** the `gemv_lm_head_m4` row states its registers and CTAs per SM and whether they match the plan's

#### Scenario: HyperConnection down at width 8
- **WHEN** `verify --verify-rows 8` runs for Flash Next on a GB10, with either storage
- **THEN** the `gemv_hc_down_inject_m8` row states its registers per thread and CTAs per SM

## ADDED Requirements

### Requirement: The 12-bit HyperConnection down width variant is checked against the 12-bit M = 1 kernel

For a down linear stored in 12 bits, `verify` SHALL pack the check's weights with escapes planted at stream
boundaries in both matrices. It SHALL check each width variant's tokens bit for bit against the 12-bit M = 1 kernel
run on each token alone (down rows, combined state, normalized streams), with distinct and with equal tokens, each with
and without a pending combine, and SHALL name the tokens that differ.

#### Scenario: Tokens match the 12-bit M = 1 kernel
- **WHEN** `verify --verify-rows 2,8` runs for Flash Next with the default storage
- **THEN** the `gemv_hc_down_inject_m2` and `_m8` rows say every token has the 12-bit M = 1 bits, with the number of escapes planted

#### Scenario: A wrong escape at width M
- **WHEN** the width kernel reads a stream-boundary escape from the wrong slot
- **THEN** the row names the tokens that differ from M = 1 and fails

### Requirement: The 12-bit HyperConnection down width variant is timed over its packed bytes without escapes

With `--bench`, each 12-bit HyperConnection down width variant SHALL be timed on zeroed packed rows and tables (the
escape-free workload the 12-bit M = 1 row also times) over rotated copies. It SHALL report GB/s over its packed bytes,
as a share of the 12-bit M = 1 kernel's escape-free GB/s from the same run. That M = 1 time SHALL be reported as its own
timing-only row, `<kernel> escape-free`, which carries the M = 1 row's error; the M = 1 row keeps its time with planted
escapes.

#### Scenario: 12-bit HyperConnection down at width 5
- **WHEN** `verify --bench --verify-rows 5` runs for Flash Next with the default storage on a GB10
- **THEN** `gemv_hc_down_inject_m5` reports its time, GB/s over the packed bytes, and its percentage of the escape-free 12-bit `gemv_hc_down_inject` GB/s from the same run

### Requirement: The verify-step estimate times one workload on both sides

The M = 1 side of a verify-step estimate SHALL time the workload its width side times. For a 12-bit HyperConnection
down class, whose M = 1 row is timed with planted escapes and whose width variants are timed without, the M = 1 side
SHALL use the M = 1 kernel's escape-free time, and with no escape-free time that width SHALL have no estimate.

#### Scenario: The planted escapes do not count toward the M = 1 side
- **WHEN** the 12-bit `gemv_hc_down_inject` row's time with planted escapes changes and its escape-free time does not
- **THEN** neither side of any verify-step estimate changes

#### Scenario: The escape-free time moves the M = 1 side alone
- **WHEN** the 12-bit `gemv_hc_down_inject` escape-free time grows by 1 us
- **THEN** the width-M estimate's M = 1 side grows by M times its launches per token, and its width side is unchanged

#### Scenario: No escape-free time, no estimate
- **WHEN** the rows have the 12-bit `gemv_hc_down_inject` M = 1 time with planted escapes but no escape-free time
- **THEN** no verify-step estimate is printed for a width that includes `gemv_hc_down_inject`
