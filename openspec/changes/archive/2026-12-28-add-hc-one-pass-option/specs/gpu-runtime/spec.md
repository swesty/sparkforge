# Spec delta

## ADDED Requirements

### Requirement: Generate can run the one-pass mixer

`generate --hc-one-pass` SHALL ingest a Flash Next prompt with the one-pass mixer. Decode's kernels SHALL NOT change. The option SHALL be refused for a dense model, with `--token-by-token` and with `--serve-steps`.

#### Scenario: Token by token
- **WHEN** `generate` is given both `--hc-one-pass` and `--token-by-token`
- **THEN** it fails naming the two options, before any weight is loaded
