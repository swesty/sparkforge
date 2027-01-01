# speculative-decoding Specification

## Purpose

Decodes several tokens per target pass on the batch-1 engine by drafting with the checkpoint's own MTP layer,
verifying the drafts in one pass, and keeping the target model's output exactly (greedy) or in distribution (sampled).

## Requirements

### Requirement: Speculation is opt-in and drafts with the checkpoint's MTP layer

`generate --mtp <k>` SHALL turn on speculative decoding with k drafts per round, for k from 1 to 4. It SHALL refuse a
model whose config has no MTP layer and any k outside 1..4, naming the reason. Without `--mtp`, decode SHALL run the
plain one-token step unchanged.

#### Scenario: Flash Next with four drafts
- **WHEN** `generate configs/qwen3.8-flash-next-nvfp4.json --mtp 4` runs on a prompt
- **THEN** each round drafts four tokens with the checkpoint's MTP layer and verifies them in one five-row target pass

#### Scenario: A model with no MTP layer
- **WHEN** `generate --mtp 4` runs a dense checkpoint whose config sets no MTP layers
- **THEN** it refuses before loading weights and says the model has no MTP layer

#### Scenario: Too many drafts
- **WHEN** `generate --mtp 5` runs Flash Next
- **THEN** it refuses and names the supported range 1..4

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

### Requirement: The MTP layer pairs each position with the next token

MTP position t SHALL take the embedding of token t + 1 and the target's final pre-mixer residual streams at t, and
predict token t + 2. After prefill, the MTP layer SHALL have written its cache entries for every prompt position before
the last, and the first round SHALL run it at the last prompt position from the first output token and the target's
streams there.

#### Scenario: First draft after prefill
- **WHEN** a 100-token prompt is prefilled and token y is sampled at position 100
- **THEN** the MTP cache holds positions 0..98 before the first round, and the first draft is the MTP prediction at position 99 from y and the target's streams at 99

### Requirement: Each verify row computes what plain decode would

Row i of a verify pass SHALL compute the target model at position P + i from the token at that position, seeing
exactly positions below P + i + 1. Its logits SHALL be bitwise equal to the plain step's logits at that position
from the same state.

#### Scenario: Verify row against plain decode
- **WHEN** a five-row verify pass runs from position P, and five plain steps run from the same state on the same five tokens
- **THEN** each row's logits equal the matching plain step's logits bit for bit

### Requirement: Greedy acceptance keeps the target's tokens exactly

At temperature 0 a round SHALL accept the longest prefix of drafts equal to the target's argmax at the row before each
draft, then emit the target's argmax at the first mismatch, or after the last draft when all match. Ties SHALL go to
the lowest token id, as in plain decode. Equality with plain decode is required for a prompt ingest that gives the same
bits on every run (`--token-by-token`); chunked ingest adds MoE outputs with atomics and is not held to it.

#### Scenario: Output with and without MTP
- **WHEN** `generate --token-by-token` runs the fleet A/B prompts at temperature 0 for 384 tokens, once with `--mtp 4` and once without
- **THEN** the two runs emit identical token ids for every prompt

#### Scenario: Second draft rejected
- **WHEN** draft 1 equals the target's argmax at row 0 and draft 2 does not equal its argmax at row 1
- **THEN** the round emits draft 1 and the target's argmax at row 1, two tokens

### Requirement: Sampled acceptance keeps the target distribution

At temperature T above 0 drafts SHALL be greedy, and draft d at row i SHALL be accepted with probability p_i(d), where
p_i is the target's softmax at temperature T. At the first rejection the token SHALL be drawn from p_i with d removed
and renormalized; when every draft is accepted, a bonus token SHALL be drawn from the last row.

#### Scenario: Distribution of the first emitted token
- **WHEN** the accept step runs a million rounds on fixed target and draft logits with different random offsets
- **THEN** the frequencies of the first emitted token match the target's p_0 by a chi-squared test at the 0.001 level

#### Scenario: Reproducible with a seed
- **WHEN** `generate --mtp 4 --token-by-token --temperature 0.7 --seed 7` runs twice on the same prompt
- **THEN** the two runs emit identical token ids

### Requirement: Rejected rows leave no trace in the model state

After a round accepts j drafts, the recurrent state (GDN state and conv history, PLE conv history) SHALL be the state
after verify row j, and KV and indexer entries past the committed length SHALL not be read by any later row before
they are rewritten. The GDN state MAY be held as the state before the round plus the logged updates of rows 0 to j.

#### Scenario: State after a partial accept
- **WHEN** a round accepts 1 of 4 drafts and the next round continues
- **THEN** every GDN state, conv history and PLE conv history equals bitwise the one plain decode reaches after the same committed tokens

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

### Requirement: Index sharing across drafts follows the checkpoint, on by default

The MTP layer's drafts after the first in a round SHALL reuse the first draft's indexer selection, plus their own new
positions, unless sharing is turned off. `--mtp-index-share on|off` SHALL decide when given; otherwise the checkpoint's
`index_share_for_mtp_iteration` SHALL decide when set; otherwise sharing SHALL be on, the default vLLM's config for the
model gives. A checkpoint that does not set the key SHALL plan and write plan.json as before.

#### Scenario: Flash Next by default
- **WHEN** `generate --mtp 4` runs Flash Next, whose config does not set `index_share_for_mtp_iteration`
- **THEN** drafts 2 to 4 reuse draft 1's selected positions and run no indexer

#### Scenario: Turned off by flag
- **WHEN** `generate --mtp 4 --mtp-index-share off` runs Flash Next
- **THEN** every draft runs its own indexer selection

#### Scenario: A checkpoint that turns it off
- **WHEN** the checkpoint's config sets `index_share_for_mtp_iteration` to false and `generate --mtp 4` runs without the flag
- **THEN** every draft runs its own indexer selection, and `--mtp-index-share on` turns sharing back on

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

### Requirement: The MTP prefill computes only the MTP layer's caches

The MTP prefill SHALL run the MTP layer only through its last cache write. After a prompt ingested in chunks it SHALL run
over blocks of prompt positions with prefill GEMMs, and otherwise in groups of 8 positions with single positions after
the last whole group. A plan that lacks a kernel for blocks SHALL say so in a note and use the groups. Admission SHALL
count the blocks' scratch where it exceeds the prompt chunk's own memory, which is free by then.

#### Scenario: Flash Next prompt in chunks
- **WHEN** `generate --mtp 4` takes in a 16,384-token Flash Next prompt in chunks
- **THEN** the MTP prefill covers positions 0..16,382 in blocks of up to 2,048, and launches no MoE, attention or final-mixer kernel for them

#### Scenario: Token by token
- **WHEN** `generate --mtp 4 --token-by-token` takes in a prompt
- **THEN** the MTP layer's caches equal, bit for bit, those of the whole layer run one position at a time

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

### Requirement: A verify pass runs each GDN layer's recurrence once

A verify pass SHALL launch each GDN layer's recurrence once for all its rows, and a round SHALL NOT copy a GDN state.

#### Scenario: Flash Next with four drafts
- **WHEN** a round of `generate --mtp 4` on Flash Next is traced
- **THEN** it holds 36 `gdn_recurrence_m5` launches, one per GDN layer, and no `gdn_recurrence`

### Requirement: Plain decode can continue after a round

The engine SHALL provide a step that applies the kept rows' logged updates to every GDN state, and a plain step after a round SHALL run only after it.

#### Scenario: Leaving speculation
- **WHEN** a round accepts 2 of 4 drafts, the kept rows' updates are applied, and plain steps follow
- **THEN** each plain step's logits equal bitwise those of a run that never speculated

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
