## ADDED Requirements

### Requirement: The final timed MoE launch is checked before the reruns

With `--bench`, every MoE layer path SHALL set its outputs to sentinels before timing. After timing, before any rerun seeds a buffer, the final timed launch's outputs SHALL be set 0's bitwise and every counter 0.

#### Scenario: A fault in the final timed launch
- **WHEN** only the final timed launch writes a wrong output
- **THEN** the layer row fails, naming the set that launch ran

### Requirement: The low router row is finite or refused

`moe::low_row` SHALL return an error unless x is finite and not all 0, the bound is a finite number, the weight is its power of two in BF16, and the weight's product with x is finite in f32 and at most -2 x bound.

#### Scenario: A bound past BF16
- **WHEN** x is [1.0] and the bound is 2^127
- **THEN** `low_row` returns an error, not an infinite weight

## MODIFIED Requirements

### Requirement: Every MoE bench set is checked over sentinels

With `--bench`, after the timed launches and outside the timed region, each MoE layer bench set SHALL run once more over sentinels. Its outputs, the F9 shared gate included, SHALL be set 0's bitwise and every counter 0, on the BF16, F9 and composed paths.

#### Scenario: A set that leaves its output unwritten
- **WHEN** a kernel skips its output write for one rotated set's experts
- **THEN** the layer row fails, naming that set

#### Scenario: A set that leaves the F9 gate unwritten
- **WHEN** the F9 gate/up skips its shared-gate write for one rotated set
- **THEN** the layer row fails, naming that set
