# Offer the resident PLE table to plain generate

## Why

A cold 16,384-token prose prompt spends 216 to 222 ms of its time to first token reading PLE rows from the
checkpoint files on the host (Linear SHA-1458). `generate --ple resident` was refused without `--mtp`, and even with
`--mtp`, where the table is resident, prompt chunks still read their rows from the files. The rows are about 23.6 MB
for 16,384 tokens; copied on the GPU from the resident table, the bandwidth floor is about 0.24 ms (unverified
arithmetic at the measured 262.6 GB/s peak).

## What Changes

- `generate` without `--mtp` accepts `--ple resident`. Disk stays the default without `--mtp`.
- With the table resident, each prompt chunk copies its PLE rows on the GPU from the resident table, in plain
  generate and in `--mtp` prompt chunks. Decode steps of plain generate still read their one token's rows on the host.
- A resident table that does not fit is refused before any weight is copied, naming the sizes; admission covers one
  decode step's host gather when the table is resident.
- `generate` reports where the table lives in its load and time-to-first-token lines, and `MemAvailable` before and
  after the copy and after the prompt-chunk memory.
- `verify` checks the chunk row copy against the host hash and gather layout, byte for byte.

## Non-goals

- Changing the default PLE mode, or choosing it automatically.
- The PLE kernels themselves (`ple_prefill_gather`, the projections, the apply).
- Decode steps' host reads of one token's rows.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `weight-loading`: plain generate chooses where the PLE table lives.
- `gpu-verification`: the chunk PLE row copy is checked against the host.

## Impact

`src/codegen.rs` (the `ple_prefill_rows` kernel), `src/input_prefill.rs`, `src/engine/chunk.rs`,
`src/engine/memory.rs`, `src/engine/speculate.rs`, `src/main.rs`, `src/speculation.rs`, and a new `verify` check.
