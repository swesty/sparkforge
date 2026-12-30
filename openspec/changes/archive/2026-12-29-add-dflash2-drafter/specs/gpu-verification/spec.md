# Spec Delta

## ADDED Requirements

### Requirement: Drafter kernels are checked against f64

`verify --drafter <config>` SHALL check every generated drafter kernel at every planned block size against an f64
reference, within 1/64. Each kernel SHALL be fed the device output of the kernel before it. Output past the rows asked
for SHALL be checked to be unwritten, and `verify` SHALL confirm that a selector writing one draft too many fails.

#### Scenario: All block sizes
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --drafter configs/qwen3.8-flash-next-dflash2.json` runs on a GB10
- **THEN** each drafter kernel has a passing row for every block size from 2 to 8

#### Scenario: A kernel with no check
- **WHEN** a drafter kernel is generated and no check covers it
- **THEN** `verify` fails and names the kernel

### Requirement: The overlapped draft pass matches its kernels run one at a time

`verify --drafter` SHALL also launch each round, its context and its block, as one graph in which every kernel may start
before the one ahead of it has finished. At every planned block size every buffer SHALL then hold the same bits as after
the same launches one at a time. Every buffer the pass writes SHALL hold NaN before the graph runs.

#### Scenario: A kernel that reads too early
- **WHEN** a drafter kernel reads its input before it waits for the kernel that writes it
- **THEN** the check fails and names the buffers that differ

### Requirement: Drafter attention is checked at its edges

The drafter's attention check SHALL cover an empty context, a context shorter than the window, one that wraps the cache,
and the first position each row may read. Positions outside a row's window SHALL hold NaN in the check.

#### Scenario: A key read from outside the window
- **WHEN** the kernel reads a key at the position just below a row's window
- **THEN** that row's output is NaN and the check fails

### Requirement: Candidate selection is checked on ties

The top-16 and selector checks SHALL compare token ids exactly with a host reference, including rows with tied logits at
the cutoff, tied selector scores, and candidates at the first and last token id.

#### Scenario: All logits equal
- **WHEN** every logit in a row is equal
- **THEN** the candidates are token ids 0 to 15

### Requirement: The drafter matches its reference implementation

`verify-weights` with a drafter SHALL run the real checkpoint on recorded inputs and compare with outputs recorded from
the reference implementation. Fed the recorded input of each stage, each layer's output SHALL be within 1/16 of the
recorded one, and a row's 16 candidates SHALL be distinct tokens that differ from the recorded ones only by tokens tied
at the cutoff.

#### Scenario: Wrong rotary layout
- **WHEN** the rotary embedding pairs elements in the interleaved layout instead of the reference's
- **THEN** the first layer's comparison fails

#### Scenario: A recording the drafter cannot run
- **WHEN** a recorded block has too many rows, positions outside the model's range, or a token outside the vocabulary
- **THEN** the command fails and names that block before the drafter reads the value

### Requirement: Recorded drafts are reproduced

Fed the recorded candidates, `verify-weights` SHALL choose the recorded drafts, except where the reference's two best
scores are within 0.25 of each other. A block's drafts after such a near tie SHALL NOT be compared, since each draft is
chosen given the one before it. The number of drafts not compared SHALL be printed. A recorded draft that is not one of
its recorded candidates SHALL be refused, naming the run and the draft.

#### Scenario: Recorded blocks
- **WHEN** the recorded blocks are drafted on a GB10
- **THEN** every compared draft equals the recorded one, and the number of drafts not compared is printed

#### Scenario: A clear choice that differs
- **WHEN** a draft differs and the reference's two best scores are more than 0.25 apart
- **THEN** the check fails and names the draft

### Requirement: The drafter's accumulated difference is bounded and reported

`verify-weights` with a drafter SHALL also run each recorded block from its first input to its drafts without replacing
any stage's input. Each layer's output SHALL stay within 1/4 of the recorded one. Drafts that differ from the recorded
ones in this run SHALL be counted and printed, those after a block's first difference included, and SHALL NOT fail the
check.

#### Scenario: A changed draft in the full run
- **WHEN** rounding carried through the layers changes a draft, and every layer stays within 1/4
- **THEN** the check passes and prints how many drafts changed

### Requirement: The draft pass is timed as a whole

With `--bench`, `verify --drafter` SHALL time each drafter kernel alone and the whole draft pass as one captured graph,
at every planned block size, with weights read from DRAM. It SHALL report the bytes read and GB/s of each.

#### Scenario: Four drafts
- **WHEN** `verify --drafter --bench` runs on a GB10 with the lane idle
- **THEN** it reports the 5-row draft pass in ms beside its bytes at 262.6 GB/s
