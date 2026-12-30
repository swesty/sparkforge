# Spec Delta

## MODIFIED Requirements

### Requirement: A verify pass is checked against plain decode

`verify` SHALL run a verify pass on real weights from a prefilled state and compare every row's logits bitwise with
plain steps from the same state, and the state selected after each accepted count with the state plain decode reaches.

#### Scenario: Every accepted count
- **WHEN** the check runs a five-row pass, selects the state for accepted counts 0 through 4 and applies the kept rows' logged updates
- **THEN** each GDN state, conv history and PLE conv history equals bitwise the state after j + 1 plain steps
  for accepted count j (the pending token, then the j kept drafts): one step for j = 0, five for j = 4

## ADDED Requirements

### Requirement: A second verify pass is checked after every accepted count

For every accepted count, `verify` SHALL run a second verify pass on real weights straight after the first pass's select, and compare its rows'
logits, and the state selected after it, bitwise with plain decode. A control that skips the kept rows' updates SHALL differ.

#### Scenario: The second pass applies the first one's updates
- **WHEN** the first pass keeps 3 rows and a second five-row pass runs from the next position
- **THEN** each of its rows' logits equal bitwise the matching plain step's

#### Scenario: A lost count
- **WHEN** the count of kept rows is set to 0 before the second pass
- **THEN** the second pass's logits differ from plain decode's, so the check can see updates that were not applied
