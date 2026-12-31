# Repeat `generate`'s output on request

## Why

`generate` can answer one prompt differently each time, even at temperature 0: its prompt chunks add the routed experts' rows in the
order they finish in. Asked twice, 12 of 30 questions gave the same text (SHA-1430). A fixed order repeats every bit of a chunk (SHA-1477),
but only tests could choose it, and the one repeatable path, `--token-by-token`, takes minutes on a long prompt.

## What Changes

- `generate --repeatable` adds the rows in a fixed order, for plain, speculative and seeded sampled decode. The default does not change.
- The prompt chunk plan carries the order, so admission counts its extra memory (1.68 GB for Flash Next).
- The option is refused where it would change nothing: dense models, `--token-by-token` and `--serve-steps`.
- The README says near the top that output can differ between runs, and names the option and its cost.

## Non-goals

- Changing the default, or making the fixed order faster.
- The same output across builds, machines or options.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `gpu-runtime`: two added requirements.

## Impact

`src/main.rs`, `src/engine/prefill.rs`, `src/engine/chunk.rs`, tests and documentation.
