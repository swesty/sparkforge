# Spec Delta

## MODIFIED Requirements

### Requirement: Speculative decode admits its extra state

When `generate --mtp` speculates, admission SHALL also cover the MTP layer's KV and indexer caches, the
conv and PLE history slots for every verify row, each GDN layer's update log, room for k + 1 provisional positions in every
cache and ring, and the resident PLE table, and SHALL refuse before any weight is copied when they do not fit. A resident
table that does not fit is refused, not moved to disk: the fallback happens only when `--ple disk` asks for it.

#### Scenario: Not enough memory
- **WHEN** `generate --mtp 4` runs while another engine holds most of the GPU's memory
- **THEN** admission refuses before any copy and names the bytes asked for and available

#### Scenario: Room for plain decode but not for speculation
- **WHEN** `generate --mtp 4` runs with memory for plain decode's load but not for the resident PLE table and the
  speculative state
- **THEN** admission refuses and names the bytes asked for and available

#### Scenario: One GDN state per layer
- **WHEN** Flash Next's arena is planned for `--mtp 4`
- **THEN** each GDN layer has one 3,145,728 B state and one 394,752 B log
