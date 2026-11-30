## Why

codex-review approved the MoE bench timed-output change with two follow-ups:

- The final timed launch wrote the same buffers as the launch before it, and every bench set produces set 0's outputs bitwise. A write that only the final launch skipped (the F9 shared gate, an output, or the router's ids) left the previous launch's values, which are exactly the bits the post-timing check expects, so it passed.
- `moe::low_row` picked its weight as 2^ceil(log2(2 x bound / |x_m|)). A ratio one f64 step above 2^k has log2 exactly k, so for x = [1.0, 2^-42] with bound 1024 + 2^-42 it tried 2048, missed the bound, and returned an error although 4096 meets it.

## What Changes

- The final timed launch writes its own outputs: the router's logits, ids and weights and every stage's outputs, set to sentinels before timing and never written by an earlier launch. Only host-side buffer choices change in the timed region; counters and split workspaces stay shared. After timing that storage must hold the routing of the set the launch ran and set 0's outputs bitwise.
- Each set's sentinel rerun also seeds the router outputs and checks the routing: the set's ids, set 0's weights, and set 0's logits with the set's rows swapped in, all bitwise.
- `moe::low_row` settles its power of two with exact comparisons: the smallest power of two, at least 1, whose product with |x_m| reaches 2 x bound.

## Impact

- Specs: gpu-verification (MODIFIED).
- Code: `src/moe.rs`, `src/verify.rs`, `tests/moe.rs`.
- No kernel or plan changes.
