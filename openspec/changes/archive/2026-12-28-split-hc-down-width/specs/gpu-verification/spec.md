# gpu-verification

## ADDED Requirements

### Requirement: A width-M HyperConnection down is checked and timed as its two launches

A width down row SHALL run `hc_down_pre_m<M>` and then the row kernel, and compare every token's three outputs bit for
bit with the M = 1 kernel, for distinct tokens and for all tokens equal. When the decode graph would chain both kernels by PDL, it SHALL also run several pairs chained
that way for both token sets, with outputs zeroed first, and compare each pair. With `--bench`, the row's time SHALL be of both launches, so
the verify-step estimate charges both.

#### Scenario: Width 5 down
- **WHEN** `verify --bench --verify-rows 5` runs for Flash Next on a GB10
- **THEN** the `gemv_hc_down_inject_m5` row names `hc_down_pre_m5`, says every token has the M = 1 bits plain and PDL-chained, and reports the time of the two launches together

#### Scenario: A read before the wait
- **WHEN** the row kernel reads the normalized streams before the kernel that writes them has finished
- **THEN** the PDL-chained check reads zeroed values, and the row names the tokens that differ and fails

### Requirement: The shared kernel of a width-M HyperConnection down has its own row

`hc_down_pre_m<M>` SHALL have one row per width, with the bitwise result for the combined state and the normalized
streams it writes, gathered over every down that launches it, and, with `--bench`, its time alone. The verify-step estimate SHALL NOT add that time, which the down
rows already include.

#### Scenario: Width 5 pre-pass
- **WHEN** `verify --bench --verify-rows 5` runs for Flash Next on a GB10
- **THEN** there is one `hc_down_pre_m5` row, which says every token has the M = 1 down's state and normalized streams, and the width-5 estimate sums as many kernel classes as before

#### Scenario: A failure seen behind one down only
- **WHEN** the combined state or a normalized stream differs from M = 1 only in the final down's check
- **THEN** the `hc_down_pre_m<M>` row fails and names that down and its tokens
