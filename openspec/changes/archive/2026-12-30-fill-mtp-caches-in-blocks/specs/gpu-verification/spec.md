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
from the same target streams. The groups' SHALL be equal bit for bit. After blocks, no 128 BF16 values in a row SHALL
differ by 0.01 of the rms or more, and no FP8 value by more than one code step and 0.01 of the rms. A control that
moves the written rows by one position SHALL fail. `verify` SHALL check both new GEMMs against the f64 reference.

#### Scenario: A prompt in chunks
- **WHEN** the check runs over a prompt that went in as chunks
- **THEN** it reports each cache's largest difference and the first round's drafts from both prefills

#### Scenario: A row of mostly zeros
- **WHEN** the reference's written rows hold zeros
- **THEN** the rms counts them, and leaves out only the room past the rows

### Requirement: The caches compared after an MTP prefill hold exactly the rows its prompt writes

A P-token prompt writes P - 1 rows of keys and of values, min(P - 1, ring slots) raw index keys and floor((P - 1) /
compress ratio) compressed keys. In both caches compared, each of these rows SHALL hold a value that is not zero, every
value SHALL be finite, and every byte past the rows SHALL be zero.

#### Scenario: The same row missing from both
- **WHEN** a row the prompt must write is all zeros both in the reference and in the cache compared with it
- **THEN** the check fails

#### Scenario: A prompt of two tokens
- **WHEN** the check runs over a 2-token prompt
- **THEN** no compressed key is due, and that cache passes only if it is all zeros after both prefills

### Requirement: Acceptance after each MTP prefill is compared over the same text

The GPU checks SHALL decode greedily from one copy of the arena after each MTP prefill (blocks, groups, one position at a
time) and SHALL require the same tokens. They SHALL report the acceptance by draft position of each, and the groups' SHALL
equal that of one position at a time.

#### Scenario: Blocks move a cache value by a code
- **WHEN** the blocks' caches differ from one position at a time within the limits
- **THEN** the tokens are equal and the report shows both acceptances over them
