# Proposal

## Why

`verify` judged the grouped atomic `down` by 1/64 of the largest output it sampled. That kernel adds each token's ten
routed rows into a BF16 accumulator and rounds at every add, so its error depends on how large the running sum gets and
on the order the adds land, not on the size of the final output. Measured on spark-5 (GB10, driver 580.178.04, CUDA
13.0.88; probes:SHA-1346-atomic-bound), the limit was wrong both ways:

- **It failed a correct kernel.** At `a1235d4`, `--seed 6 --prefill-tokens 2048` gives 1.5748e-2 against 1.5625e-2 at
  4,096 tokens: token 4055, column 2389, 14.4375 where the ordered output is 14.6875. The ten adds can leave nine
  different values there, by order, and 14.4375 is one of them. It uses 18% of its adds' rounding bound.
- **It passed a broken one.** With the atomic path skipping one routed row's add, the check read 6.62e-3 at 2,048 tokens
  and 6.10e-3 at 4,096, and passed both.

The specs disagreed too: `kernel-codegen` bounds the atomic path by its adds' half-steps "and not by the stage
tolerance", and `gpu-verification` held it to the tolerance.

## What Changes

- The grouped check holds the atomic output to its adds' rounding bound around the ordered output, at every token and
  column, with the same `atomic_steps` bound the whole-layer check uses.
- The ordered output is still held to 1/64 of the f64 reference, and still repeats bitwise.
- The atomic row prints the largest share of the bound used, that token, and the largest sampled difference from f64.

## Non-goals

- Changing any kernel, or the general 1/64 tolerance.
- Making the ordered mode the production path (the golden-logprob work decides that).

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `gpu-verification`: "The two combine modes agree, and the ordered one repeats exactly" judges the atomic path by its
  adds' bound. `kernel-codegen` already says this and does not change.

## Impact

- `src/moe_prefill.rs` (`atomic_worst`), `src/verify/moe_prefill.rs`, `src/verify/moe_layer_prefill.rs` (same check,
  shared code), `tests/moe_prefill.rs`.
- `verify` copies the ordered run's f32 rows back to the host: 1.68 GB at 16,384 tokens.
- Docs: `docs/kernels.md`, `knowledge/playbooks/prefill-gemm.md`.
