# Spec Delta

## ADDED Requirements

### Requirement: The MTP layer loads only when speculation is on

With `--mtp`, every `mtp.*` tensor the MTP layer needs SHALL be checked for shape and dtype, loaded, and admitted
with the decode weights before CUDA starts; its routed experts SHALL be repacked for the decode GEMV as the target's
are. Without `--mtp`, no `mtp.*` tensor SHALL be copied.

#### Scenario: Flash Next with MTP
- **WHEN** `generate --mtp 4` loads Flash Next
- **THEN** the MTP layer's tensors, about 1.60 GB including 512 W4A16 NVFP4 experts, are admitted and copied with the decode weights

#### Scenario: Flash Next without MTP
- **WHEN** `generate` loads Flash Next without `--mtp`
- **THEN** the admitted bytes are the same as before this change and no `mtp.*` tensor is read

### Requirement: Speculative decode admits its extra state

With `--mtp`, admission SHALL also cover the MTP layer's KV and indexer caches, the recurrent-state slots for every
verify row, room for k + 1 provisional positions in every cache and ring, and the resident PLE table, and SHALL refuse
before any weight is copied when they do not fit.

#### Scenario: Not enough memory
- **WHEN** `generate --mtp 4` runs while another engine holds most of the GPU's memory
- **THEN** admission refuses before any copy and names the bytes asked for and available
