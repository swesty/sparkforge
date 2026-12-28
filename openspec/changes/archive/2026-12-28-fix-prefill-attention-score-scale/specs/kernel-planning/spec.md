## ADDED Requirements

### Requirement: A chunk longer than the positions gets no QSA prefill plan

When the planned prefill tokens exceed the positions the caches hold, the plan SHALL hold no QSA prefill plan and SHALL carry a note naming both numbers.

#### Scenario: Chunk longer than the model's positions
- **WHEN** a hybrid model with 8,192 positions is planned for 16,384 prefill tokens
- **THEN** it gets no QSA prefill plan, and the note names 16,384 tokens and 8,192 positions

#### Scenario: Chunk as long as the positions
- **WHEN** a hybrid model with 16,384 positions is planned for 16,384 prefill tokens
- **THEN** it gets a QSA prefill plan
