## MODIFIED Requirements

### Requirement: The verify-step estimate sums only generated kernel classes

With `--bench`, the report SHALL include a per-step estimate for each verify width. Both its width side and its M = 1
side SHALL sum only the kernel classes that have a generated variant at that width, and the estimate SHALL state how
many classes it sums. A `planned` variant SHALL NOT be timed; it is listed as skipped. The GDN recurrence is one of these classes.

#### Scenario: Default storage at width 5
- **WHEN** `verify --bench --verify-rows 5` runs for Flash Next with the default `auto` storage
- **THEN** `gemv_hc_down_inject_m5`, `gemv_hc_down_final_m5` and `gdn_recurrence_m5` are timed, and the width-5 estimate sums 12 kernel
  classes, as it does with `--bf16-storage checkpoint`

#### Scenario: A planned class is left out
- **WHEN** a kernel class's width-5 variant is `planned`
- **THEN** it is listed as skipped and not timed, and the width-5 estimate sums one class fewer and says so

#### Scenario: Per-step estimate
- **WHEN** `verify --bench --verify-rows 5,8` runs for Flash Next on a GB10
- **THEN** the report prints a width-5 and a width-8 step estimate, each with the U it assumed for the MoE layers

## ADDED Requirements

### Requirement: The width-M GDN recurrence is checked for every accepted count

For each generated `gdn_recurrence_m<M>`, `verify` SHALL compare every output row bitwise with M chained `gdn_recurrence` launches. For every accepted count from 0 to M it
SHALL compare the state that the next launch stores, and the state `gdn_state_fold` stores, bitwise with the state after that many chained launches. The checks SHALL
run on random tokens and on the crafted inputs of the `gdn_recurrence` check. A failure SHALL name the kernel, the width and the row or count.

#### Scenario: One update too many
- **WHEN** a width-5 kernel applies four log entries when three tokens were accepted
- **THEN** the check fails and names the kernel, width 5 and accepted count 3

### Requirement: The log a recurrence pass leaves is checked for every accepted count

For every accepted count from 0 to M, `verify` SHALL compare the log that a `gdn_recurrence_m<M>` launch leaves after applying that many updates bitwise with the log
that a launch of the same tokens from the same state leaves with nothing to apply. A failure SHALL name the kernel, the width and the count.

#### Scenario: An old log kept
- **WHEN** a width-5 kernel writes its log only when no tokens were accepted
- **THEN** the check fails and names the kernel, width 5 and each accepted count from 1 to 5

### Requirement: The routers are timed on scores that do not tie

With `--bench`, `moe_router` and every `moe_router_m<M>` SHALL be timed on weights and activations whose logits differ, so the top-k works on as many
candidates as real scores give it.

#### Scenario: Width 8 router time
- **WHEN** `verify --bench --verify-rows 8` runs for Flash Next on a GB10
- **THEN** `moe_router_m8` is timed over rotated copies of random router weights, not zeros
