# Spec Delta

## ADDED Requirements

### Requirement: A drafter's scores are recorded at every output position

A recording run SHALL decode a prompt greedily with plain decode and, before each output token after the first, run the drafter's block from the pending
token. For each such position it SHALL save the drafts, how many of them in a row equal the tokens plain decode goes on to emit, and every candidate's
selector score at each draft position, highest first. A count that the output's end cut short SHALL be marked as cut off.

#### Scenario: The fleet prompts
- **WHEN** the run records the 8 short fleet prompts at 7 drafts from a block of 8, with 384 output tokens each
- **THEN** each prompt has 383 records of 7 drafts and 7 rows of 16 scores, and its output equals plain decode's

#### Scenario: The records are a round's drafts
- **WHEN** rounds with the same drafts and block start at positions that were recorded
- **THEN** the drafts of each round equal the recorded ones, for the small checkpoint on a GB10

#### Scenario: The end of the output
- **WHEN** a position is 3 tokens before the end of the output and its first 3 drafts all agree
- **THEN** its record says 3 and that it is cut off

### Requirement: Recorded scores are the drafter's own

The recorded scores SHALL be computed from the candidates, logits and hidden states that the drafter's kernels left on the device. The recording run SHALL
fail, naming the position, if a draft is not the choice those scores give, within the tolerance of the drafter's selection check, or if a draft's hidden states are
not the selector's projection of that draft's row of the block's output, within 1/64 of the row's largest value.

#### Scenario: A wrong score
- **WHEN** a recorded score is computed from another row's hidden states, whether or not the same candidate still scores highest
- **THEN** the run fails and names the position
