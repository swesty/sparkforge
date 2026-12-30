# Spec Delta

## ADDED Requirements

### Requirement: The decode load carries the MTP layer with or without speculation

For a checkpoint with an MTP layer, the decode weight load SHALL check, copy and admit every `mtp.*` tensor whether or
not `--mtp` is given, its routed experts repacked for the decode GEMV as the target's are, so `--mtp` adds no weight
bytes and plain decode's plans and admitted bytes are unchanged by this change.

#### Scenario: Flash Next with MTP
- **WHEN** `generate --mtp 4` loads Flash Next
- **THEN** the MTP layer's tensors, about 1.60 GB including 512 W4A16 NVFP4 experts, are among the copied decode weights, and the admitted weight bytes equal those of the same load without `--mtp`

#### Scenario: Flash Next without MTP
- **WHEN** `generate` loads Flash Next without `--mtp`
- **THEN** the admitted bytes are the same as before this change

### Requirement: Speculative decode admits its extra state

With `--mtp`, admission SHALL also cover the MTP layer's KV and indexer caches, the recurrent-state slots for every
verify row, room for k + 1 provisional positions in every cache and ring, and the resident PLE table, and SHALL refuse
before any weight is copied when they do not fit.

#### Scenario: Not enough memory
- **WHEN** `generate --mtp 4` runs while another engine holds most of the GPU's memory
- **THEN** admission refuses before any copy and names the bytes asked for and available
