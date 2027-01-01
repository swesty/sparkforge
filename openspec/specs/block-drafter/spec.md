# block-drafter Specification

## Purpose

Drafts a block of tokens for speculative decoding with a DFlash2 checkpoint, in one pass over the target model's hidden
states and its last token. It covers what the drafter computes, not how the engine accepts its drafts.

## Requirements

### Requirement: The drafter's shape comes from its own config

The drafter's layers, widths, heads, window, block size, convolution, selector and tapped target layers SHALL come from
the checkpoint's `config.json`. A feature the kernels do not compute SHALL be refused by name, never ignored. A window
shorter than 8 positions, the rows of a full block, SHALL be refused.

#### Scenario: The Flash Next drafter
- **WHEN** `incoai/Qwen3.8-Flash-Next-DFlash2`'s config is read
- **THEN** the plan has 5 layers, a 2,048-position window, a trained block of 8, top-16 candidates and taps after target layers 5, 15, 25, 35 and 45

#### Scenario: An unsupported head grouping
- **WHEN** a drafter config has other than 4 query heads per key/value head
- **THEN** planning fails and names both head counts

#### Scenario: An unsupported feature
- **WHEN** a drafter config sets `is_causal: true`, a final logit softcap, or a full-attention layer
- **THEN** planning fails and names that setting and its value

#### Scenario: A window shorter than a block
- **WHEN** a drafter config sets `sliding_window` to 7
- **THEN** it is refused, naming the setting and 7, and a config with 8 is accepted

### Requirement: A drafter must fit its target

The drafter SHALL be refused when its hidden size, vocabulary or `num_target_layers` differs from the target's, or when
a tapped layer is not one of the target's layers. The error SHALL name both values.

#### Scenario: Wrong target
- **WHEN** the Flash Next drafter is planned with `configs/llama-3.1-8b.json` as its target
- **THEN** planning fails, naming the two hidden sizes

### Requirement: The draft count is chosen apart from the block

The drafter SHALL run blocks of 2 to 8 rows and return 1 to 7 drafts, at most one fewer than the block's rows. The block
SHALL default to one row more than the draft count. Only the returned rows SHALL go through the target's `lm_head`.

#### Scenario: Four drafts
- **WHEN** four drafts are asked for with no block size
- **THEN** the block pass runs 5 rows and `lm_head` runs 4

#### Scenario: Four drafts from the trained block
- **WHEN** four drafts are asked for with a block of 8
- **THEN** the block pass runs 8 rows, `lm_head` runs on the first 4 mask rows, and the drafts are those 4 positions

#### Scenario: Too many drafts
- **WHEN** eight drafts, or four drafts from a block of 4, are asked for
- **THEN** planning fails and names the supported range

### Requirement: The context is the target's completed layer outputs

For each tapped layer the drafter SHALL take the target's residual after that layer's MoE output has been added, averaged
over the HyperConnection streams. The taps of one position SHALL be concatenated in the config's order.

#### Scenario: Pending block output
- **WHEN** target layer 5's MoE output is still pending, to be added by layer 6's first mixer
- **THEN** the tap for layer 5 includes that output

### Requirement: Context keys and values cover committed positions only

The drafter SHALL project each context position once through `fc`, `hidden_norm` and every layer's key and value
projections, with the key normalized and rotated at that position. Context and block rotations SHALL use the cosine and
sine rounded to BF16, as the reference does. A block SHALL read no key or value of a position that was drafted and
rejected.

#### Scenario: Rejected drafts
- **WHEN** context rows are written for 5 verified positions, only 2 are committed, and the next block starts at the third
- **THEN** the block overwrites the other 3 before any row reads them, and its drafts equal those of a cache that never held them

#### Scenario: Long prompt
- **WHEN** a 16,384-token prompt is given as context
- **THEN** only the last 2,048 positions are projected, and the drafts equal those after projecting all of them

### Requirement: Block rows attend to the window and to each other

A block SHALL hold the anchor token at position P and the mask token at the positions after it. A row at position q
SHALL attend to every context position above q - window and to every row of the block, later rows included. A key or
value at any other position SHALL NOT change the row's output, even if it is NaN.

#### Scenario: A later row
- **WHEN** the token at the block's last row changes
- **THEN** the first row's attention output changes

#### Scenario: The edge of the window
- **WHEN** a block starts at position 5,000 with a 2,048-position window
- **THEN** its first row reads position 2,953 and not 2,952, and its second row does not read 2,953

#### Scenario: The shortest window
- **WHEN** a block of 8 rows runs with an 8-position window and its anchor token changes
- **THEN** the last row's attention output changes

#### Scenario: NaN at the edge of the window
- **WHEN** a 5-row block starts at position 5,000 with a 2,048-position window and the value at position 2,953 is NaN
- **THEN** rows 1 to 4 equal those of a cache with any other value there

### Requirement: Convolutions stay inside the block

Each layer's attention and MLP SHALL run between two grouped two-tap convolutions, whose coefficients come from the
input of the first. The first row SHALL take no value from before the block. Coefficients, products and sums SHALL round
to BF16 where the reference does.

#### Scenario: First row
- **WHEN** a block is computed from any anchor
- **THEN** row 0's convolution output uses only the current-row tap

### Requirement: Drafts come from the selector's greedy path

At each draft position the selector SHALL score the 16 highest `lm_head` logits, given the token chosen at the position
before (the anchor at the first), and choose the highest score. Equal logits or scores SHALL go to the lowest token id.

#### Scenario: The predecessor changes the choice
- **WHEN** two candidates' logits are equal and the selector scores one higher after the chosen predecessor
- **THEN** that candidate is drafted

#### Scenario: Tied logits at the cutoff
- **WHEN** the 16th and 17th highest logits of a row are equal
- **THEN** the candidate with the lower token id is kept

### Requirement: Drafter calls refuse unusable buffers

The context call and the draft call SHALL check every buffer's size and alignment, the positions and the row counts
before their first launch. A refused call SHALL launch nothing. The kernels read positions from device memory, so a
kernel that reads or writes the cache SHALL also check the position it finds, and leave the cache alone for rows outside
the model's.

#### Scenario: Position past the model's limit
- **WHEN** a block would end past the target's last position
- **THEN** the call fails, names the position, and leaves the cache unchanged

#### Scenario: A stale position on the device
- **WHEN** a launch or a replayed graph finds a negative position, or one whose rows end past the last position
- **THEN** the cache is unchanged, and attention does not read it

### Requirement: An anchor that is no token reads no table

The kernels read the anchor token from device memory. One outside the vocabulary SHALL count as a row of zeros in the
embedding and predecessor tables, and SHALL NOT be looked up in them. The drafts of a pass with a bad anchor or a bad
position mean nothing, but SHALL be tokens of the vocabulary.

#### Scenario: An anchor outside the vocabulary
- **WHEN** a pass finds -1 or the vocabulary's size as its anchor
- **THEN** no row beside either table changes any output, and every draft is a token of the vocabulary

### Requirement: The selector reports its confidence in each draft

With each draft the selector SHALL write its confidence: the draft's score less the logarithm of the summed exponentials of the other 15 candidates' scores
at that position. Writing it SHALL NOT change which candidate is chosen.

#### Scenario: Two candidates share the probability
- **WHEN** two candidates score the same and the other 14 score 100 less
- **THEN** the draft's confidence is 0 within 1/64

#### Scenario: A clear choice
- **WHEN** the best candidate scores 5 more than one other, and the other 14 score 100 less
- **THEN** the draft's confidence is 5 within 1/64
