# Proposal

## Why

`silu_mul` computes `silu(gate) x up`, one row per step of its grid's y. For Flash Next's prefill layer the manifest's
grid has one row per `--prefill-tokens` token. `verify` made one-row buffers and launched that whole grid, so it read and
wrote past both (5.2 MB from a 2,560 B input at 2,048 tokens) and crashed at 32,768 with `CUDA_ERROR_ILLEGAL_ADDRESS`
(probes:runs/2026-12-25-SHA-1323-variant-main-32768).

SHA-776 stopped the overrun by launching one row whatever the grid. The check now covers row 0 only: a kernel that gets
any later row wrong passes it. The whole-layer check sees such a fault only through the layer's output: with the last
row zeroed it failed at 2,048 tokens and passed at 4,096 (1.54e-2 against 1.5625e-2; probes:SHA-1343-silu-rows). It also takes the row width from the routed expert, while the prefill layer generates the
kernel at the shared expert's width. Both are 640 for Flash Next.

## What Changes

- The check makes buffers for every row of the manifest's grid, gives each row its own input, launches the grid and
  compares every row, each against its own largest value.
- The width comes from the generated kernel's source.
- It then launches the first row alone into its own output and checks it, the launch decode makes.
- `--bench` still times one row, because the token estimate counts that time once per expert. Its GB/s counts one row.
- The row's text says how many rows were checked and which was worst.

## Non-goals

- Changing the kernel or its grid.
- Guard regions around every output buffer (SHA-1320).

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `gpu-verification`: "The silu_mul check launches the rows it has buffers for" becomes "The silu_mul check covers every
  row of its grid".

## Impact

- `src/verify.rs`, `src/reference.rs` (`silu_mul_worst`), `src/codegen.rs` (`silu_mul_inter`), `src/estimate.rs`
  (`max_err` moved there from `src/verify.rs`), `tests/reference.rs`, `tests/moe_layer_prefill.rs`.
- At 32,768 tokens the check holds 84 MB of input and 42 MB of output on the GPU.
