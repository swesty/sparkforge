# Spec Delta

## ADDED Requirements

### Requirement: Verify can write its result as JSON

`verify --json <path>` SHALL write one JSON document with a record per result row (kernel, case, worst error, tolerance, passed, and microseconds and GB/s when timed), an overall pass, and the host, GPU, driver, CUDA version and commit. The text output and the exit status SHALL be the same as without `--json`.

#### Scenario: A check fails
- **WHEN** `verify --json out.json` runs and one check's worst error is above 1/64
- **THEN** that row has `passed: false`, the overall pass is false, and the command exits non-zero as it does without `--json`

#### Scenario: Unchecked kernel
- **WHEN** a generated kernel gets no check
- **THEN** its failing row from the coverage guard appears in the JSON with `passed: false`

#### Scenario: Timed run
- **WHEN** `verify --bench --json out.json` runs
- **THEN** each timed row carries its microseconds and GB/s, and untimed rows carry neither
