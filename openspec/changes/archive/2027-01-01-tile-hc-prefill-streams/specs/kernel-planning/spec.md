## ADDED Requirements

### Requirement: The chunk plan says which streams are tiled

In a plan with the one pass, the chunk plan SHALL mark a mixer's combined streams as tiled when every stage that reads them is an attention or MoE mixer, and SHALL size them for whole 128-token tiles. All other streams SHALL stay in rows, as SHALL every stream that the caller names because something outside the target's stages reads it. With `--hc-exact` every stream SHALL stay in rows.

#### Scenario: Flash Next
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** the streams before the PLE stage and the final mixer's input are in rows, every other mixer's are tiled, and no stream takes more bytes than in rows

#### Scenario: A drafter's taps
- **WHEN** the chunk plan is made for a run with a DFlash2 drafter
- **THEN** the streams of each tapped layer are in rows, and a tap on tiled streams is refused

## MODIFIED Requirements

### Requirement: A prompt chunk counts the mixers as built

When the plan holds a mixer prefill plan, the chunk plan SHALL NOT list the HyperConnection mixer as missing a kernel. It SHALL count the norm factors, the partial sums and, with 12-bit down weights or the one pass, one mixer's rebuilt or reordered weights as scratch that lives for one mixer only.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** its missing kernels do not name the HyperConnection mixer, and the mixer's scratch does not set the peak of the chunk's values
