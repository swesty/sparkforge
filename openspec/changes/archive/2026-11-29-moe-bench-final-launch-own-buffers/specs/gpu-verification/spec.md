## MODIFIED Requirements

### Requirement: The final timed MoE launch is checked before the reruns

With `--bench`, every MoE layer path SHALL give the final timed launch its own router and stage outputs, set to sentinels before timing and written by no earlier launch. After timing they SHALL hold the routing of the set that launch ran and set 0's outputs bitwise, with every counter 0.

#### Scenario: A fault in the final timed launch
- **WHEN** only the final timed launch writes a wrong output
- **THEN** the layer row fails, naming the set that launch ran

#### Scenario: A write skipped by the final timed launch
- **WHEN** only the final timed launch skips a write, such as the F9 shared gate
- **THEN** the layer row fails, naming the set that launch ran

### Requirement: Every MoE bench set is checked over sentinels

With `--bench`, after the timed launches and outside the timed region, each MoE layer bench set SHALL run once more over sentinels. Its routing SHALL be its own, its outputs, the F9 shared gate included, set 0's bitwise, and every counter 0, on the BF16, F9 and composed paths.

#### Scenario: A set that leaves its output unwritten
- **WHEN** a kernel skips its output write for one rotated set's experts
- **THEN** the layer row fails, naming that set

#### Scenario: A set that leaves the F9 gate unwritten
- **WHEN** the F9 gate/up skips its shared-gate write for one rotated set
- **THEN** the layer row fails, naming that set

### Requirement: The low router row is finite or refused

`moe::low_row` SHALL use the smallest power of two, at least 1, whose product with x's largest entry reaches 2 x bound, chosen by exact comparison. It SHALL return an error unless x is finite and not all 0, the bound is a finite number, and that weight and its logit are finite.

#### Scenario: A bound past BF16
- **WHEN** x is [1.0] and the bound is 2^127
- **THEN** `low_row` returns an error, not an infinite weight

#### Scenario: A bound just above a power of two
- **WHEN** x is [1.0, 2^-42] and the bound is 1024 + 2^-42
- **THEN** the weight is -4096
