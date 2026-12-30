## MODIFIED Requirements

### Requirement: The decode load carries the MTP layer with or without speculation

The decode weight load SHALL check, copy and admit every `mtp.*` tensor whether or not `--mtp` is given, its routed
experts repacked for the decode GEMV as the target's are. `--mtp` SHALL add only the NVFP4 copy of `lm_head` its drafts
are scored with (spec `speculative-decoding`), admitted beside the full head. With `--mtp-draft-head off` it SHALL add no
weight bytes. Plain decode's plans and admitted bytes SHALL NOT depend on either option.

#### Scenario: Flash Next with MTP
- **WHEN** `generate --mtp 4` loads Flash Next
- **THEN** the MTP layer's tensors, about 1.60 GB including 512 W4A16 NVFP4 experts, are among the copied decode weights, and the admitted weight bytes are those of the same load without `--mtp` plus the copy's 357,580,804

#### Scenario: Flash Next with MTP and the full head
- **WHEN** `generate --mtp 4 --mtp-draft-head off` loads Flash Next
- **THEN** the admitted weight bytes equal those of the same load without `--mtp`

#### Scenario: Flash Next without MTP
- **WHEN** `generate` loads Flash Next without `--mtp`
- **THEN** no copy of the head is loaded or admitted
