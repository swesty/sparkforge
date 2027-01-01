# Spec Delta

## ADDED Requirements

### Requirement: The selector reports its confidence in each draft

With each draft the selector SHALL write its confidence: the draft's score less the logarithm of the summed exponentials of the other 15 candidates' scores
at that position. Writing it SHALL NOT change which candidate is chosen.

#### Scenario: Two candidates share the probability
- **WHEN** two candidates score the same and the other 14 score 100 less
- **THEN** the draft's confidence is 0 within 1/64

#### Scenario: A clear choice
- **WHEN** the best candidate scores 5 more than one other, and the other 14 score 100 less
- **THEN** the draft's confidence is 5 within 1/64
