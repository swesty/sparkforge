## Why

codex-review approved the MoE decode follow-ups with two gaps in the rotating MoE layer bench:

- A tie at the routing cutoff aborted the bench on a correct router. Set c's router swaps the selected rows with set c's, but swapping two tied rows changes nothing, and a tied expert with a lower id than a set member keeps winning the tie-break, so the rotation's routing check failed.
- The bench checked the output once, after the timed launches. A kernel that skipped the output write only for the experts of one rotated set inherited an earlier set's correct output and passed.

## What Changes

- The layer fixture plants a tie at the cutoff (the first unselected expert gets a copy of the last selected row), then gives every expert tied at the cutoff a router row whose logit is exact and below every other (`moe::low_row`). The selection is read again after each step, and no expert may tie the cutoff before the sets are built.
- The bench sets and their routers come from `moe::bench_sets` and `moe::swap_rows`, and `moe::cutoff_ties` finds the tied experts.
- After the timed launches, outside the timed region, each set runs once more over sentinels. Its outputs must be set 0's bitwise and every counter 0, on all three layer paths.

## Impact

- Specs: gpu-verification (ADDED).
- Code: `src/moe.rs`, `src/verify.rs`, `tests/moe.rs`.
- No kernel or plan changes.
