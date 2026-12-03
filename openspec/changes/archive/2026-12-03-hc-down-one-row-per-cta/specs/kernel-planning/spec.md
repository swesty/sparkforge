## MODIFIED Requirements

### Requirement: HyperConnection mixers run as two kernels

Each BF16 HyperConnection mixer SHALL be planned as two kernels. The down kernel (`hc_down_inject`, or `hc_down_final` for the mixer with no injection rows) SHALL run one CTA of hidden / 8 threads per output row, a grid of (N, 1, 1), with no workspace and no counters. The up kernel (`hc_up`) SHALL have 8 warps per block, one output per warp and a grid of ceil(hidden/8).

#### Scenario: Flash Next mixers
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `hc_down_inject` (N 324) has grid (324, 1, 1) and 320 threads per block, `hc_down_final` (N 320) has grid (320, 1, 1), neither has a workspace or counters, and `hc_up` has grid (320, 1, 1) and 256 threads per block

### Requirement: A HyperConnection kernel is planned only for shapes it compiles

A HyperConnection kernel SHALL get its plan only when the shape meets its preconditions: for the down kernels, hidden a multiple of 256 and at most 8192 (hidden / 8 threads per block, at most 1024), and at most `streams` injection rows; for the up kernel, lowrank a multiple of 8 and at most 512. Otherwise that kernel SHALL stay `planned` with no source.

#### Scenario: Shapes the kernels cannot compile
- **WHEN** the Flash Next config sets `hc_lowrank` to 520, or `hidden_size` to 2688, 8448 or 65536
- **THEN** `hc_up` (for 520), or both down kernels (for 2688, 8448 and 65536), get no HyperConnection plan and stay `planned` with no source, while the other kernels are still generated

#### Scenario: The widest stream a row's CTA takes
- **WHEN** the Flash Next config sets `hidden_size` to 8192
- **THEN** both down kernels get a HyperConnection plan with 1024 threads per block

#### Scenario: A rank only the down kernels take
- **WHEN** the Flash Next config sets `hc_lowrank` to 321
- **THEN** both down kernels (325 and 321 rows) are generated and verified, and `hc_up` stays planned
