# Spec Delta

## ADDED Requirements

### Requirement: The decode bench can write its result as JSON

`generate --bench-ctx ... --json <path>` SHALL write one JSON document with, for each context length, every timed step's milliseconds, the median, tok/s and the planner's ceiling, plus the host, GPU, driver, CUDA version and commit. The text output SHALL be the same as without `--json`.

#### Scenario: Two contexts
- **WHEN** `generate --bench-ctx 4096,32768 --json out.json` runs
- **THEN** the JSON has one record per context, each with its step times, median, tok/s and ceiling

#### Scenario: Repeated runs
- **WHEN** the judge times a candidate five times at 4K
- **THEN** each run's JSON gives the per-step times, so the judge can take the median across runs
