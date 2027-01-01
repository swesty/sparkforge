# Spec Delta

## ADDED Requirements

### Requirement: The draft count can follow the drafter's confidence

With `--drafts auto` each round SHALL draft 7 tokens and verify the first 2, 4, 6 or 7 of them. The count SHALL be the one whose expected tokens, less the run's
tokens per ms times that count's round time, are the most. Expected tokens SHALL come from the drafts' confidences, and round times from a fixed table. The
count SHALL NOT exceed the smallest of the four that can spend the budget left. A confidence that is not a number SHALL fail the run, naming the round.

#### Scenario: Confident drafts
- **WHEN** the drafter's confidence is 10 for all 7 drafts and the budget is not near its end
- **THEN** the round verifies 7 drafts

#### Scenario: An unsure drafter
- **WHEN** the drafter's confidence is -5 for the first draft
- **THEN** the round verifies 2 drafts

#### Scenario: Near the end of the budget
- **WHEN** 3 tokens of the budget are left
- **THEN** the round verifies 2 drafts, whatever their confidence

### Requirement: A run that chooses its counts repeats

The count SHALL depend only on the drafts' confidences, the tokens emitted so far and fixed numbers, never on measured time. Above temperature 0 it SHALL be chosen
before the round's random numbers are drawn.

#### Scenario: The same seed twice
- **WHEN** `generate --drafter <dir> --drafts auto --token-by-token --temperature 0.8 --seed 7` runs twice
- **THEN** both runs verify the same counts in the same order and emit the same tokens

### Requirement: A run that chooses its counts reports them

A run that chooses its counts SHALL print how many rounds verified each count, and `--json` SHALL carry the drafts each round verified, in order. A draft
position that no round verified SHALL report an acceptance of 0.

#### Scenario: A run that chooses its counts
- **WHEN** 10 rounds verify 2 drafts, 30 verify 7, and 15 of the 30 accept the seventh
- **THEN** the output says 10 rounds of 2 and 30 of 7, lists all 40 counts in order, and gives 0.5 for the seventh position

### Requirement: Choosing the count needs the 8-row block

`--drafts auto` with a block shorter than 8 rows SHALL be refused before any weight is copied, naming the reason. Without `--drafts`, a block shorter than 8
rows SHALL verify a fixed 5 drafts, or as many as it gives.

#### Scenario: Choosing from a short block
- **WHEN** `--drafts auto --drafter-block 6` is given
- **THEN** it refuses and says that `auto` needs a block of 8 rows

## MODIFIED Requirements

### Requirement: A round runs from one captured graph

A speculative round with a fixed draft count (MTP catch-up, the remaining drafts, the verify pass and acceptance) SHALL replay one captured CUDA
graph with no host work between rounds. The round SHALL stop at a stop token or the token budget, emitting nothing
after it.

#### Scenario: Budget ends inside a round
- **WHEN** a run with a budget of 10 tokens has emitted 8 and the next round would accept 4 drafts
- **THEN** it emits 2 tokens and finishes with exactly 10

#### Scenario: Stop token inside a round
- **WHEN** a round accepts drafts whose second token is a stop token
- **THEN** the run emits tokens up to and including the stop token and finishes

### Requirement: A speculative run reports throughput and acceptance

A speculative run SHALL print tokens per second, the number of rounds, the mean tokens emitted per round, for each
draft position the fraction of the rounds that verified it which accepted it, which drafter ran (with DFlash2, its block's rows) and which head
scored the drafts. `--json` SHALL carry these and the drafts each round accepted. A run with no round SHALL report 0 for each number.

#### Scenario: Fleet A/B prompts
- **WHEN** `generate --mtp 4 --json` runs one of the fleet A/B prompts for 384 tokens
- **THEN** the output records tok/s, rounds, mean emitted per round, four per-position acceptance rates, and that drafts were scored with the 4-bit copy

#### Scenario: No round
- **WHEN** `generate --mtp 4 --steps 1 --json` runs
- **THEN** the output records 0 rounds, 0 decode tokens, and 0 for decode tok/s, the mean emitted per round and each of the four acceptance rates

#### Scenario: A DFlash2 run
- **WHEN** `generate --drafter <dir> --drafts 4 --drafter-block 8 --json` runs
- **THEN** the output names the drafter `dflash2`, a block of 8 rows, four per-position acceptance rates and, for every round, how many of its drafts were accepted

### Requirement: Speculation can draft with a DFlash2 checkpoint

`generate --drafter <dir>` SHALL draft each round with the DFlash2 checkpoint in `dir`. `--drafts` SHALL set the drafts
verified a round, 1 to 7 or `auto`, and `--drafter-block` the rows of the block, k + 1 to 8. The default SHALL be `auto` with an 8-row block.
`--drafter` with `--mtp`, a drafter that does not fit the target, and a count outside the range
SHALL be refused before any weight is copied, naming the reason.

#### Scenario: Default shape
- **WHEN** `generate --drafter <Qwen3.8-Flash-Next-DFlash2>` runs Flash Next
- **THEN** each round runs one 8-row block and one target pass of 3, 5, 7 or 8 rows, and no MTP kernel

#### Scenario: Fewer drafts from the trained block
- **WHEN** `--drafts 4` is given
- **THEN** each round runs an 8-row block and a 5-row target pass

#### Scenario: A block shorter than the default drafts need
- **WHEN** `--drafter-block 4` is given without `--drafts`
- **THEN** each round verifies 3 drafts

#### Scenario: Both drafters
- **WHEN** `--drafter` and `--mtp 4` are given
- **THEN** the command refuses and names both options

#### Scenario: Too many drafts
- **WHEN** `--drafter` is given with `--drafts 8`, or with `--drafts 4 --drafter-block 4`
- **THEN** it refuses and names the supported ranges

### Requirement: A DFlash2 round keeps the target's guarantees

A round that drafts with DFlash2 SHALL accept, roll back and stop as a round that drafts with the MTP layer does. With a fixed count it SHALL replay one captured
graph with no host work between rounds. With a chosen count it SHALL replay one captured graph per round, one of four that share the model's state, and the host SHALL
only read the round's result and choose the next graph in between. From the same prompt state its greedy output SHALL equal plain decode's.

#### Scenario: Greedy output
- **WHEN** `generate --token-by-token` runs the fleet A/B prompts at temperature 0, with `--drafter` (its count fixed or chosen) and without
- **THEN** the runs emit identical token ids for every prompt

#### Scenario: The end of the budget
- **WHEN** 3 tokens of the budget are left and a round accepts 7 drafts
- **THEN** it emits 3 tokens and the run finishes

#### Scenario: The model's last positions
- **WHEN** the prompt and the output leave fewer positions than one block below the target's or the drafter's limit
- **THEN** the run is refused before any weight is copied and names the limit
