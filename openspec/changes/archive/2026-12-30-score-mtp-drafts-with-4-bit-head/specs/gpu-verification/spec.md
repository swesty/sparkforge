## ADDED Requirements

### Requirement: Drafts scored with the copy are checked against the copy

When the plan scores MTP drafts with the 4-bit copy of `lm_head`, `verify`'s check of the MTP layer SHALL hold the
draft's scores to the product with the copy as the host quantizes it from the checkpoint. The draft token SHALL be that
product's argmax or within a near-tie of it, as with the full head.

#### Scenario: Flash Next with the copy
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --mtp 4 --draft-head` runs the MTP check on the checkpoint
- **THEN** the draft's scores are within tolerance of the copy's product

### Requirement: A change of draft head is measured against the head it replaces

The fleet A/B benchmark of `generate --mtp` SHALL be run with the 4-bit draft head and with the full one in one session,
the two alternating, before either is the default.

#### Scenario: Two draft heads
- **WHEN** the 4-bit draft head is compared with the full one at k = 4
- **THEN** the record holds tok/s, tokens per round and per-position acceptance for both
