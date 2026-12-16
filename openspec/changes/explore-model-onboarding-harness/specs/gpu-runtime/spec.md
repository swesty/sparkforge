# Spec Delta

## ADDED Requirements

### Requirement: The decode bench can write its result as JSON

`generate --bench-ctx ... --json <path>` SHALL write one JSON document with, for each context length, every timed step's milliseconds, the median, tok/s and the planner's ceiling, plus the host, GPU, driver, CUDA version and commit. The text output SHALL be the same as without `--json`. The result is evidence for PRs and CI logs; the onboarding judge does not take its acceptance timings from it.

#### Scenario: Two contexts
- **WHEN** `generate --bench-ctx 4096,32768 --json out.json` runs
- **THEN** the JSON has one record per context, each with its step times, median, tok/s and ceiling

### Requirement: Decode can be driven one forced token at a time

`generate --serve-steps` SHALL read requests on stdin and answer each on stdout. A prefill request consumes token ids at positions 0 to n-1, and a decode request consumes one token at the next position. The answer to either SHALL give the top-1 token id for the position after the last token consumed.

#### Scenario: Teacher-forced steps
- **WHEN** the caller prefills 4,096 tokens, then sends a decode request consuming A at position 4096, then one consuming B at 4097, then a score request naming C, with A, B and C distinct
- **THEN** the prefill's answer gives the top-1 for position 4096 and no logprob, the first decode's answer gives the top-1 for 4097 and log P(A | prefix), the second gives the top-1 for 4098 and log P(B | prefix, A), and the score's answer gives log P(C | prefix, A, B) with no top-1

#### Scenario: Agrees with greedy generate
- **WHEN** each decode request forces the top-1 token from the previous answer, starting from the same prompt as `generate`
- **THEN** the top-1 tokens equal `generate`'s greedy output for the same number of steps

### Requirement: A token's logprob is asked for after its position is predicted

No `--serve-steps` request SHALL name a token for a position whose top-1 has not been answered. The answer to a decode request SHALL give the logprob its consumed token had in the prediction before it. A score request names one token for the position last predicted; it SHALL consume nothing, run no decode step, and be answered with that token's logprob.

#### Scenario: The scored token arrives after the prediction
- **WHEN** the caller has received the answer holding the top-1 for position p
- **THEN** no request sent before that answer named or consumed a token at position p

#### Scenario: Scoring runs no step
- **WHEN** a score request follows a decode request
- **THEN** the position does not advance and no decode kernel launches

### Requirement: A served answer echoes its request's id

Every `--serve-steps` request SHALL carry an id as its last field, and its answer SHALL echo that id.

#### Scenario: An answer echoes its request's id
- **WHEN** two requests carry different ids
- **THEN** each answer carries the id of its own request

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
