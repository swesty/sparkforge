## MODIFIED Requirements

### Requirement: Plain generate chooses where the PLE table lives

`generate` without `--mtp` or `--drafter` SHALL load the PLE table on disk by default and resident with
`--ple resident`. Resident, with `--drafter` too, prompt chunks SHALL take their PLE rows from the GPU copy of the table, not from the checkpoint files, and those rows
SHALL hold the bytes `--ple disk` reads. A resident table that does not fit SHALL be refused before any weight is
copied, naming the bytes asked for and available.

#### Scenario: Resident without MTP
- **WHEN** `generate --ple resident` runs a 16,384-token prompt on Flash Next
- **THEN** no prompt chunk reads PLE rows from the checkpoint files, and it reports that the table is resident

#### Scenario: Prompt chunks with a drafter
- **WHEN** `generate --drafter <dir>` takes a prompt in as chunks
- **THEN** no chunk reads PLE rows from the checkpoint files

#### Scenario: The default stays on disk
- **WHEN** `generate` runs on Flash Next without `--mtp`, `--drafter` or `--ple`
- **THEN** the PLE table stays on disk and prompt chunks read their rows from the checkpoint files

#### Scenario: A resident table that does not fit
- **WHEN** `generate --ple resident` runs with memory for the load with the table on disk but not resident
- **THEN** admission refuses before any copy, names the bytes asked for and available, and suggests `--ple disk`
