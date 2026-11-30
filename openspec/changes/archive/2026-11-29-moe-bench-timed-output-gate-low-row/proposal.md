## Why

codex-review approved the MoE bench rotation change with three gaps in the rotating MoE layer bench and its host helper:

- The F9 sentinel reruns seeded and checked the activations and the output, but not the shared-gate scalar `sg`, which the down stage reads from its own buffer. A set whose gate/up skipped the `sg` write read the previous set's gate and could reproduce set 0's output bitwise.
- The per-set reruns seeded the outputs before anything read the timed batch's result, so a fault confined to the final timed launch was written over and passed.
- `moe::low_row` returned an infinite BF16 weight for a finite bound (x = [1.0], bound 2^127 needs 2^128) instead of an error.

## What Changes

- Every MoE layer path sets its outputs to sentinels before timing and, after timing and before any rerun seeds a buffer, requires the final timed launch's outputs to be set 0's bitwise with every counter 0. The row names the set that launch ran.
- The F9 path also sets `sg` to a sentinel (NaN) before the repeat launch, before timing and before each set's rerun, and compares its bits with set 0's.
- `moe::low_row` returns an error unless x is finite and not all 0, the bound is a finite number, the weight is the intended power of two in BF16, and its product with x is finite in f32 and at most -2 x bound.

## Impact

- Specs: gpu-verification (ADDED, MODIFIED).
- Code: `src/moe.rs`, `src/verify.rs`, `tests/moe.rs`.
- No kernel or plan changes.
