# Spec Delta

## ADDED Requirements

### Requirement: Draft confidences are checked against f64

`verify --drafter` SHALL compare every confidence the selector writes with an f64 reference, within 1/64, including rows with tied scores and rows whose best
score is far above the rest. Entries past the drafts asked for SHALL be checked to be unwritten.

#### Scenario: A sum that includes the draft
- **WHEN** the kernel's sum over the other candidates also counts the draft itself
- **THEN** the check fails

### Requirement: Rounds of changing counts are checked against plain decode

A check on a checkpoint's weights SHALL run rounds of 2, 4, 6 and 7 drafts in every order of two, each after a round that accepted none, some and all of its drafts.
Before each pass the rows past its width SHALL hold NaN or an invalid token in every per-row buffer it shares with the other counts. Output, tapped
rows and the drafter's cache SHALL equal plain decode's as in a round of one count.

#### Scenario: A wide round after a narrow one
- **WHEN** the small checkpoint is checked on a GB10 and a 7-draft round follows a 2-draft round that accepted 1
- **THEN** its output, taps and cache match plain decode's

#### Scenario: A stale row is read
- **WHEN** a pass reads a row past its width
- **THEN** the check fails

### Requirement: The cost of choosing a count each round is measured

A run on the real checkpoints SHALL time rounds of 7 drafts replayed in batches against rounds of 7 drafts with the host's read after each, alternating on the same
prompts, and rounds held at each of 2, 4, 6 and 7 drafts with the read. All SHALL emit plain decode's tokens. The added time a round SHALL be reported.

#### Scenario: The first measurement
- **WHEN** the run finishes on spark-5 with neither the GPU nor the CPU shared
- **THEN** its record holds the added ms a round and the mean round time at each of the four counts

### Requirement: A recording names the head that scored it

Each prompt's record SHALL name the head that scored the drafts, the 4-bit copy or the full head.

#### Scenario: The full head
- **WHEN** the same prompt is recorded with the 4-bit copy and with the full head
- **THEN** the two records differ in the head they name

## MODIFIED Requirements

### Requirement: A drafter's scores are recorded at every output position

A recording run SHALL decode a prompt greedily with plain decode and, before each output token after the first, run the drafter's block from the pending
token. For each such position it SHALL save the drafts, how many of them in a row equal the tokens plain decode goes on to emit, every candidate's
selector score at each draft position, highest first, and which of those scores is the draft's. A count that the output's end cut short SHALL be marked as cut off.

#### Scenario: The fleet prompts
- **WHEN** the run records the 8 short fleet prompts at 7 drafts from a block of 8, with 384 output tokens each
- **THEN** each prompt has 383 records of 7 drafts and 7 rows of 16 scores, and its output equals plain decode's

#### Scenario: The records are a round's drafts
- **WHEN** rounds with the same drafts and block start at positions that were recorded
- **THEN** the drafts of each round equal the recorded ones and the tokens it emits equal the recorded output's, for the small checkpoint on a GB10

#### Scenario: A last round with a wrong token
- **WHEN** one token of the budget is left and the round emits another token than the recorded output's
- **THEN** the comparison fails and names the position

#### Scenario: The end of the output
- **WHEN** a position is 3 tokens before the end of the output and its first 3 drafts all agree
- **THEN** its record says 3 and that it is cut off

#### Scenario: A near tie
- **WHEN** the drafter drafts the candidate whose reference score is second by 0.00008
- **THEN** the record says that the draft's score is the second one
