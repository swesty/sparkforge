## ADDED Requirements

### Requirement: Rotated benches evict L2 before their warm-ups

With `--bench`, a back-to-back row whose launch n reads copy n mod copies of its data SHALL first evict L2 by reading 3 x L2 of other memory on the GPU, SHALL wait for that read, and SHALL count its warm-ups in n. The eviction buffer SHALL be allocated once per run. A row that reads the same data every launch SHALL NOT evict. PDL-chained rows and the QSA select bench keep their own rules.

#### Scenario: Setup wrote the copies just before the timing
- **WHEN** `verify --bench` times `gemv_shared_down` for `configs/qwen3.8-flash-next-nvfp4.json`, whose setup has just written its weight copies
- **THEN** the eviction's read replaces those lines in L2 before the first warm-up

#### Scenario: Warm-ups and timed launches read different copies
- **WHEN** `gdn_recurrence` is timed over 24 rotated states after 3 warm-ups
- **THEN** the warm-ups update states 0 to 2 and the first timed launch updates state 3

#### Scenario: The final timed launch of the MoE layer bench
- **WHEN** a MoE layer path checks the outputs of its final timed launch
- **THEN** the launch and its expert set are found by counting the warm-ups, and no earlier launch wrote those outputs

#### Scenario: A row that rotates nothing
- **WHEN** `verify --bench` times `rmsnorm`
- **THEN** no eviction is queued ahead of its launches
