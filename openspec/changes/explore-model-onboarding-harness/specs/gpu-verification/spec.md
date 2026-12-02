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

### Requirement: Verify can check the plannable part of a config with gaps

`verify <config> --allow-gaps` SHALL collect every gap the way `sparkforge gaps` does, plan and check every kernel for the features it can plan, apply the coverage guard to those kernels, and list each skipped blocking gap. It SHALL exit non-zero on any failing check, and its result SHALL say that it is partial. Without `--allow-gaps`, `verify` SHALL keep failing on the first gap.

#### Scenario: One gap left
- **WHEN** `verify --allow-gaps` runs on a config whose `rope_scaling` is now supported but whose `kv_lora_rank` is not
- **THEN** it checks the kernels the planner generates, including the rope kernels, lists `kv_lora_rank` as skipped, and marks its result partial

#### Scenario: Plain verify on the same config
- **WHEN** `verify` runs on that config without `--allow-gaps`
- **THEN** it fails on the `kv_lora_rank` gap as before
