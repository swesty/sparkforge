# Spec Delta

## ADDED Requirements

### Requirement: The decode bench can write its result as JSON

`generate --bench-ctx ... --json <path>` SHALL write one JSON document with, for each context length, every timed step's milliseconds, the median, tok/s and the planner's ceiling, plus the host, GPU, driver, CUDA version and commit. The text output SHALL be the same as without `--json`. The result is evidence for PRs and CI logs; the onboarding judge does not take its acceptance timings from it.

#### Scenario: Two contexts
- **WHEN** `generate --bench-ctx 4096,32768 --json out.json` runs
- **THEN** the JSON has one record per context, each with its step times, median, tok/s and ceiling

### Requirement: Decode can be driven one forced token at a time

`generate --serve-steps` SHALL read requests on stdin and answer each on stdout. Every answer predicts the position after the last token consumed: its top-1 token id and, when the request names an expected token for that position, that token's logprob. A prefill request consumes token ids at positions 0 to n-1. A decode request consumes one token at the next position.

#### Scenario: Teacher-forced steps
- **WHEN** the caller prefills 4,096 tokens expecting A, then sends a decode request consuming A at position 4096 expecting B, then one consuming B at 4097 expecting C, with A, B and C distinct
- **THEN** the answers give the top-1 and log P(A) for position 4096, then for position 4097 with log P(B | prefix, A), then for position 4098 with log P(C | prefix, A, B)

#### Scenario: Agrees with greedy generate
- **WHEN** each decode request forces the top-1 token from the previous answer, starting from the same prompt as `generate`
- **THEN** the top-1 tokens equal `generate`'s greedy output for the same number of steps

### Requirement: A served step can return its activations

When a decode request asks for them, `generate --serve-steps` SHALL also return the per-layer activations for that step's position.

#### Scenario: Activations requested
- **WHEN** a decode request asks for activations on a model with 32 layers
- **THEN** the answer carries one activation vector per layer boundary the oracle records, for that position

### Requirement: A served step starts only when requested

`generate --serve-steps` SHALL NOT start a decode step before that step's request arrives, and SHALL answer each step as soon as its output is on the host.

#### Scenario: No early work
- **WHEN** the caller waits 100 ms before sending the next decode request
- **THEN** no decode kernel for that step launches until the request arrives
