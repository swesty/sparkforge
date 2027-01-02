## ADDED Requirements

### Requirement: The chunk plan says which mixers store no streams

In a plan with the one pass, a layer's attention mixer SHALL store no combined streams when the layer's MoE mixer is their only reader. The chunk plan SHALL then hold no buffer for them, and SHALL keep the streams, the block output and the injections that the attention mixer reads intact until the MoE mixer has run. Every other mixer SHALL store its streams, as SHALL the mixers that the caller names because something outside the target's stages reads theirs, and every mixer with `--hc-exact`.

#### Scenario: Flash Next
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** all 48 attention mixers store no streams, and no stage overwrites what the layer's MoE mixer still reads

#### Scenario: A drafter's taps
- **WHEN** the chunk plan is made for a run with a DFlash2 drafter
- **THEN** the attention mixers of the tapped layers store their streams, in rows

### Requirement: Chunk values are placed by size and lifetime

The chunk plan SHALL place its values in the order of their bytes times the stages they live for, largest first, each at the lowest offset that no value alive at the same time takes. At 16,384 tokens the gaps SHALL take less than two block outputs beyond the live peak.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** its values take less than 168 MB more than the most that is alive in one stage
