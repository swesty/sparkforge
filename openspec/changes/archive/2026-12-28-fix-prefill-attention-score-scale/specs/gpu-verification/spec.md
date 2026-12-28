## MODIFIED Requirements

### Requirement: QSA prefill attention is checked with NaN values

`verify` SHALL put NaN bytes in V at positions that only some of a block's tokens selected and at the last token's own position, and SHALL require NaN exactly in the outputs that read them and the unchanged run's bits everywhere else. The output buffer SHALL be filled again before that run, and an output that still holds the fill SHALL fail.

#### Scenario: NaN reaches a neighbour
- **WHEN** the attention lets a NaN reach a token of the block that did not select its position
- **THEN** its row fails

#### Scenario: Output left unwritten
- **WHEN** the attention's second pass writes only the outputs that turned NaN
- **THEN** its row fails

## ADDED Requirements

### Requirement: QSA prefill attention is checked on exactly equal scores

`verify` SHALL run the attention on two positions whose keys each cancel exactly against the query and whose values differ in sign in one dimension, and SHALL compare it with f64.

#### Scenario: Query rounded after scaling
- **WHEN** the attention scales and rounds the query before the dot product
- **THEN** its row fails

### Requirement: QSA prefill key codes differ from f64 only by rounding

Every key code SHALL be checked for every token. It MAY be one step from the f64 reference's. It MAY be further only when a norm, sine or cosine within f32 rounding of a BF16 tie gives exactly that code, and the row SHALL report how many are.

#### Scenario: Norm next to a rounding tie
- **WHEN** a norm rounds to the other BF16 neighbour than in f64 and the rotation's two products nearly cancel, so the key code is two steps off
- **THEN** the row passes and counts the code

#### Scenario: Key code two steps off
- **WHEN** the prep writes a key code two steps from the reference's and no factor is next to a tie
- **THEN** its row fails

### Requirement: QSA prefill lists are well formed

Every block's list SHALL be checked to name each group once, with a mask of tokens the block has.

#### Scenario: Group listed twice
- **WHEN** a block's list names one group for its first token and again for its second
- **THEN** the selection's row fails
