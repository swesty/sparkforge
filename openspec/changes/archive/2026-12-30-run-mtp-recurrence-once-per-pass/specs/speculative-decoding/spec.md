# Spec Delta

## MODIFIED Requirements

### Requirement: Rejected rows leave no trace in the model state

After a round accepts j drafts, the recurrent state (GDN state and conv history, PLE conv history) SHALL be the state
after verify row j, and KV and indexer entries past the committed length SHALL not be read by any later row before
they are rewritten. The GDN state MAY be held as the state before the round plus the logged updates of rows 0 to j.

#### Scenario: State after a partial accept
- **WHEN** a round accepts 1 of 4 drafts and the next round continues
- **THEN** every GDN state, conv history and PLE conv history equals bitwise the one plain decode reaches after the same committed tokens

## ADDED Requirements

### Requirement: A verify pass runs each GDN layer's recurrence once

A verify pass SHALL launch each GDN layer's recurrence once for all its rows, and a round SHALL NOT copy a GDN state.

#### Scenario: Flash Next with four drafts
- **WHEN** a round of `generate --mtp 4` on Flash Next is traced
- **THEN** it holds 36 `gdn_recurrence_m5` launches, one per GDN layer, and no `gdn_recurrence`

### Requirement: Plain decode can continue after a round

The engine SHALL provide a step that applies the kept rows' logged updates to every GDN state, and a plain step after a round SHALL run only after it.

#### Scenario: Leaving speculation
- **WHEN** a round accepts 2 of 4 drafts, the kept rows' updates are applied, and plain steps follow
- **THEN** each plain step's logits equal bitwise those of a run that never speculated
