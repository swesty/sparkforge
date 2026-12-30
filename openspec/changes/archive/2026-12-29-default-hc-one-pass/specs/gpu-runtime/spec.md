# Spec delta

## REMOVED Requirements

### Requirement: Generate can run the one-pass mixer

**Reason**: The one pass is the default.
**Migration**: Drop `--hc-one-pass`. Use `--hc-exact` for the former default.

## ADDED Requirements

### Requirement: Generate can run the exact mixer

`generate` SHALL ingest a Flash Next prompt with the mixer version its plan holds, the one pass by default, and with the exact kernels under `--hc-exact`. Decode's kernels SHALL NOT change. The option SHALL be refused for a dense model, with `--token-by-token` and with `--serve-steps`.

#### Scenario: Token by token
- **WHEN** `generate` is given both `--hc-exact` and `--token-by-token`
- **THEN** it fails naming the two options, before any weight is loaded
