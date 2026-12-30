## MODIFIED Requirements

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

## ADDED Requirements

### Requirement: An anchor that is no token reads no table

The kernels read the anchor token from device memory. One outside the vocabulary SHALL count as a row of zeros in the
embedding and predecessor tables, and SHALL NOT be looked up in them. The drafts of a pass with a bad anchor or a bad
position mean nothing, but SHALL be tokens of the vocabulary.

#### Scenario: An anchor outside the vocabulary
- **WHEN** a pass finds -1 or the vocabulary's size as its anchor
- **THEN** no row beside either table changes any output, and every draft is a token of the vocabulary
