# Copy the PLE rows of `--drafter` prompt chunks on the device

## Why

`generate --drafter` keeps the PLE table resident, but its prompt chunks read their PLE rows from the checkpoint files.
`--ple resident` and `--mtp` prompts already copy them on the GPU (change `offer-resident-ple-for-generate`), and the two
changes met in a merge. The requirement for plain `generate` also says that the table is on disk by default without
`--mtp`, which is not so with `--drafter`.

## What Changes

- Prompt chunks of `generate --drafter` copy their PLE rows on the GPU from the resident table, and admission no longer
  counts a chunk's gather on the host for them.
- The requirement names `--drafter` beside `--mtp`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `weight-loading`: the PLE table's default place, and where a drafter's prompt chunks take their rows.

## Impact

`src/engine/block_drafter.rs`, `src/engine/memory.rs`, `src/verify/block_round.rs`.
