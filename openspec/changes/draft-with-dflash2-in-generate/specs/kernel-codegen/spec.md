## ADDED Requirements

### Requirement: The round's kernels do not need an MTP layer

A plan for a block drafter with k drafts SHALL generate the row positions, accept, state select and device PLE row
kernels for k drafts, k from 1 to 7, and none of the MTP layer's. A plan with `--mtp` SHALL generate the source it did
before.

#### Scenario: Seven drafts
- **WHEN** Flash Next is planned for a block drafter with 7 drafts
- **THEN** `accept_greedy`, `accept_sampled`, `state_select`, `verify_row_positions` and `ple_ngram_rows` are generated for 8 rows, and no kernel's name starts with `mtp_` or `gemv_mtp_`
