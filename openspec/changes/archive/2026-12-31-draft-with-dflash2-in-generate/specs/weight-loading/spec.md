## ADDED Requirements

### Requirement: Speculation with a drafter is admitted as one load

With `generate --drafter`, one admission SHALL cover the target's load, the drafter's weights, cache, buffers and largest
host copy, and room for one block of provisional positions, before any weight is copied. The MTP layer's caches SHALL NOT
be counted or allocated.

#### Scenario: Room for the target only
- **WHEN** `generate --drafter` runs with memory for the target's speculative load but not for the drafter's
- **THEN** admission refuses before any copy and names the bytes asked for and available
