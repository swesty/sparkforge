# Spec Delta

## ADDED Requirements

### Requirement: The decode bench can write its result as JSON

`generate --bench-ctx ... --json <path>` SHALL write one JSON document with, for each context length, every timed step's milliseconds, the median, tok/s and the planner's ceiling, plus the host, GPU, driver, CUDA version and commit. The text output SHALL be the same as without `--json`. The result is evidence for PRs and CI logs; the onboarding judge does not take its acceptance timings from it.

#### Scenario: Two contexts
- **WHEN** `generate --bench-ctx 4096,32768 --json out.json` runs
- **THEN** the JSON has one record per context, each with its step times, median, tok/s and ceiling

### Requirement: Decode can be driven one forced token at a time

`generate --serve-steps` SHALL read requests on stdin and answer each on stdout. A prefill request gives token ids and is answered once the KV cache is filled. A decode request gives one token, which runs at the next position, and is answered with the top-1 token id for the position after it and, when the request names the expected next token, that token's logprob.

#### Scenario: Teacher-forced steps
- **WHEN** the caller prefills 4,096 held-out tokens and then sends 64 decode requests, one at a time, each forcing the next held-out token
- **THEN** it returns 64 answers in order, each with that position's top-1 token and the forced token's logprob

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
