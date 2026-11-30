## Why

codex-review approved the change that made `moe::low_row` settle its power of two by exact comparison, with one follow-up. The step-down loop, `while big > 1 && big / 2 x |x_m| >= 2 x bound`, never ends when big is +infinity, because inf / 2 is still inf. Finite inputs reach that state in two ways: the log2 estimate overflows (x = [1.0] with bound f64::MAX, or x = [0.5] with bound 2^1022), or the step-up loop doubles a finite 2^1023 to infinity (x = [1.0] with bound 2^1022 (1 + 2^-52), whose log2 rounds to exactly 1023). Each call hangs instead of returning the error the requirement promises.

## What Changes

- `moe::low_row` keeps its power of two in [1, 2^127]. No finite BF16 weight is 2^128 or more, so the estimate is clamped to that range and the step up stops at 2^127. Both loops then end, and the existing check refuses a weight that still misses the bound.

## Impact

- Specs: gpu-verification (MODIFIED).
- Code: `src/moe.rs`, `tests/moe.rs`.
- No kernel, plan or verify changes.
