# Spec Delta

## ADDED Requirements

### Requirement: The MTP prefill in groups is checked against the whole layer

The GPU checks SHALL compare the MTP layer's keys, values, raw index keys and compressed index keys after the MTP
prefill in groups with those of the whole layer run one position at a time, bit for bit, and the first round after them.
A control that skips a group SHALL differ.

#### Scenario: Prompt with a remainder
- **WHEN** the check runs over a prompt whose MTP positions are not a multiple of 8
- **THEN** all four caches and the first round's tokens are equal, and the control's caches are not

### Requirement: The MTP prefill in blocks and in groups is checked against one position at a time

The GPU checks SHALL compare the four caches after blocks, and after groups, with those after one position at a time
from the same target streams. The groups' SHALL be equal bit for bit. After blocks, any 128 BF16 values in a row SHALL
differ by less than 0.01 of the rms, and no FP8 value by more than one code step and 0.01 of the rms. A control that
moves the caches by one position SHALL fail. `verify` SHALL check both new GEMMs against the f64 reference as it does every
prefill GEMM.

#### Scenario: A prompt in chunks
- **WHEN** the check runs over a prompt that went in as chunks
- **THEN** it reports each cache's largest difference and the first round's drafts from both prefills

### Requirement: Acceptance after each MTP prefill is compared over the same text

The GPU checks SHALL decode greedily from one copy of the arena after each MTP prefill (blocks, groups, one position at a
time) and SHALL require the same tokens. They SHALL report the acceptance by draft position of each, and the groups' SHALL
equal that of one position at a time.

#### Scenario: Blocks move a cache value by a code
- **WHEN** the blocks' caches differ from one position at a time within the limits
- **THEN** the tokens are equal and the report shows both acceptances over them
