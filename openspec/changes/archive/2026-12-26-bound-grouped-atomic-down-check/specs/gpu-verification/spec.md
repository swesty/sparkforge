## MODIFIED Requirements

### Requirement: The two combine modes agree, and the ordered one repeats exactly

`verify` SHALL run the atomic and the ordered `down` paths on the same intermediate, each over an accumulator preset to the same nonzero values. The ordered path SHALL be within tolerance of the reference, and SHALL give bitwise identical accumulators when run again over NaN sentinel rows. The atomic path SHALL be held, at every token and column, to the layer check's atomic bound around the ordered path, and not to the tolerance.

#### Scenario: Ordered repeat
- **WHEN** the ordered path runs twice on the 16K chunk
- **THEN** the accumulators are bitwise identical, the ordered path is within tolerance of the reference, and the atomic path is within its bound of the ordered one

#### Scenario: Combine skips a slot
- **WHEN** `moe_prefill_combine` leaves out each token's last slot
- **THEN** the ordered path's reference check fails

#### Scenario: Correct adds over the tolerance
- **WHEN** the atomic path leaves 14.4375 where the ordered path leaves 14.6875, from a preset of -0.72265625 and ten rows added in an order whose running sum passes 26, and the largest sampled output is 15.875
- **THEN** the atomic check passes at 0.18 of the bound, although 0.25 / 15.875 is over 1/64

#### Scenario: Atomic path skips one row
- **WHEN** the atomic path leaves out one routed row's add on the Flash Next 4K chunk
- **THEN** the atomic check fails and names that row's token

#### Scenario: Ordered run leaves a row unwritten
- **WHEN** the ordered repeat does not write one routed row, so its NaN sentinel stays
- **THEN** the check fails: the atomic bound is computed from the preset and from the rows that repeat wrote
