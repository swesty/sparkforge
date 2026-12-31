## ADDED Requirements

### Requirement: Speculation can draft with a DFlash2 checkpoint

`generate --drafter <dir>` SHALL draft each round with the DFlash2 checkpoint in `dir`. `--drafts` SHALL set the drafts
verified a round, 1 to 7, and `--drafter-block` the rows of the block, k + 1 to 8. By default a round SHALL verify 5
drafts of an 8-row block. `--drafter` with `--mtp`, a drafter that does not fit the target, and a count outside the range
SHALL be refused before any weight is copied, naming the reason.

#### Scenario: Default shape
- **WHEN** `generate --drafter <Qwen3.8-Flash-Next-DFlash2>` runs Flash Next
- **THEN** each round runs one 8-row block and one 6-row target pass, and no MTP kernel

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

### Requirement: The drafter's context follows the committed tokens

Before every block the drafter's cache SHALL hold the key and value of each committed position in its window, from the
target's streams at that position. They SHALL come from the prompt's own pass and then from each verify pass, with no
further target pass. A tapped layer directly before the PLE layer, or the target's last layer, SHALL be refused.

#### Scenario: After a partial accept
- **WHEN** a round at position 100 verifies 5 rows and accepts 1 draft
- **THEN** the next block starts at 102, its cache holds positions 100 and 101 from that round's rows, and no row reads what the round wrote at 102 to 104

#### Scenario: A prompt longer than the window
- **WHEN** a 16,384-token prompt is taken in as chunks
- **THEN** positions 14,336 to 16,383 are appended to the drafter's cache, and no other

#### Scenario: A tap with no stored sum
- **WHEN** a drafter config taps the target's last layer
- **THEN** the run is refused and names the layer

### Requirement: A DFlash2 round keeps the target's guarantees

A round that drafts with DFlash2 SHALL accept, roll back and stop as a round that drafts with the MTP layer does, and SHALL replay one captured
graph with no host work between rounds. From the same prompt state its greedy output SHALL equal plain decode's.

#### Scenario: Greedy output
- **WHEN** `generate --token-by-token` runs the fleet A/B prompts at temperature 0, with `--drafter` and without
- **THEN** both runs emit identical token ids for every prompt

#### Scenario: The end of the budget
- **WHEN** 3 tokens of the budget are left and a round accepts 7 drafts
- **THEN** it emits 3 tokens and the run finishes

#### Scenario: The model's last positions
- **WHEN** the prompt and the output leave fewer positions than one block below the target's or the drafter's limit
- **THEN** the run is refused before any weight is copied and names the limit

## MODIFIED Requirements

### Requirement: Speculation needs the resident PLE table

A model with n-gram PLE SHALL speculate only with its PLE table resident, so the verify rows' PLE rows are found on
the device. When the table would be read from disk, `generate --mtp` and `generate --drafter` SHALL decode without
speculation and print that speculation is off because the PLE table is on disk.

#### Scenario: PLE table on disk
- **WHEN** `generate --mtp 4` runs Flash Next with the PLE table in disk mode
- **THEN** it prints that speculation is off because the PLE table is on disk, and decodes with the plain step

#### Scenario: DFlash2 with the table on disk
- **WHEN** `generate --drafter <dir> --ple disk` runs Flash Next
- **THEN** it prints the same reason, and loads no drafter

### Requirement: A speculative run reports throughput and acceptance

A speculative run SHALL print tokens per second, the number of rounds, the mean tokens emitted per round, for each
draft position the fraction of rounds that accepted it, which drafter ran (with DFlash2, its block's rows) and which head
scored the drafts. `--json` SHALL carry these and the drafts each round accepted. A run with no round (one output token)
SHALL report 0 rounds, 0 decode tokens, and 0 for tokens per second, the mean per round and every acceptance rate.

#### Scenario: Fleet A/B prompts
- **WHEN** `generate --mtp 4 --json` runs one of the fleet A/B prompts for 384 tokens
- **THEN** the output records tok/s, rounds, mean emitted per round, four per-position acceptance rates, and that drafts were scored with the 4-bit copy

#### Scenario: No round
- **WHEN** `generate --mtp 4 --steps 1 --json` runs
- **THEN** the output records 0 rounds, 0 decode tokens, and 0 for decode tok/s, the mean emitted per round and each of the four acceptance rates

#### Scenario: A DFlash2 run
- **WHEN** `generate --drafter <dir> --drafts 4 --drafter-block 8 --json` runs
- **THEN** the output names the drafter `dflash2`, a block of 8 rows, four per-position acceptance rates and, for every round, how many of its drafts were accepted
