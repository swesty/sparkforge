# Test that prompt chunks repeat when the experts' rows are added in a fixed order

## Why

A prompt run twice at temperature 0 can give other tokens. The suspected cause was the prefill experts' `down`, which adds rows in BF16 in
the order they finish in, but no whole chunk had been run with a fixed order, and the cost of one had not been timed.

## What Changes

- `ChunkRunner::set_combine` picks how a chunk adds the routed experts' rows. The default stays atomic, and `generate` has no option for it.
- A GPU test repeats prompt chunks in both modes, requires equal bits in the ordered one, and names the first MoE stage that differs.
- `verify --bench --moe-routes` also times the ordered `down` with its combine.

## Non-goals

- Changing the default, or adding an option to `generate`.
- Decode kernels, and sampling above temperature 0.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `gpu-verification`: one added requirement, and the grouped prefill bench also times the ordered path.

## Impact

`src/engine/chunk.rs`, `src/verify/moe_prefill.rs`, `tests/prefill_chunk.rs` and the documentation.
