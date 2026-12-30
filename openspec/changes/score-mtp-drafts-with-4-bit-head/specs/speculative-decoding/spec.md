## ADDED Requirements

### Requirement: MTP drafts are scored with a 4-bit copy of the head by default

With `--mtp`, every MTP draft SHALL be scored with the NVFP4 copy of `lm_head`, unless `--mtp-draft-head off` is given.
The verify pass and the plain step SHALL score with the full head either way, so every emitted token is the full head's
choice. When the model cannot have the copy, drafts SHALL use the full head and `generate` SHALL print why.
`--mtp-draft-head` without `--mtp` SHALL be refused.

#### Scenario: Flash Next by default
- **WHEN** `generate --mtp 4` runs Flash Next
- **THEN** each round launches `gemv_lm_head_draft` four times and `gemv_lm_head_m5` once, and no `gemv_lm_head`

#### Scenario: Turned off by flag
- **WHEN** `generate --mtp 4 --mtp-draft-head off` runs Flash Next
- **THEN** each round launches `gemv_lm_head` four times, and the run loads no copy of the head

#### Scenario: Greedy output with either head
- **WHEN** `generate --mtp 4 --token-by-token` runs the fleet A/B prompts at temperature 0 with the copy on and off
- **THEN** both give the token ids of plain decode for every prompt

#### Scenario: A tied head
- **WHEN** a model with an MTP layer ties its head to the embedding and runs with `--mtp 4`
- **THEN** its drafts use the full head and the run prints that the copy needs an untied `lm_head`

## MODIFIED Requirements

### Requirement: A speculative run reports throughput and acceptance

A speculative run SHALL print tokens per second, the number of rounds, the mean tokens emitted per round, for each
draft position the fraction of rounds that accepted it, and which head scored the drafts. `--json` SHALL carry the same
fields. A run that ends before its first round (one output token) SHALL report 0 rounds, 0 decode tokens, and 0 for
decode tokens per second, the mean emitted per round and every acceptance rate.

#### Scenario: Fleet A/B prompts
- **WHEN** `generate --mtp 4 --json` runs one of the fleet A/B prompts for 384 tokens
- **THEN** the output records tok/s, rounds, mean emitted per round, four per-position acceptance rates, and that drafts were scored with the 4-bit copy

#### Scenario: No round
- **WHEN** `generate --mtp 4 --steps 1 --json` runs
- **THEN** the output records 0 rounds, 0 decode tokens, and 0 for decode tok/s, the mean emitted per round and each of the four acceptance rates
