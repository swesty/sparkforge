## Why

codex-review approved the change that lets the QSA select bench run untimed when its L2 eviction has no memory, with one follow-up. The untimed row still ran its launches through `time_us` and discarded the time afterwards. `time_us` records CUDA events, synchronizes and reads the elapsed time, and an error from any of those returned out of `qsa_indexer` before the row checked its output slots and counter, ending `verify`. A timing error the row would have discarded anyway could skip its correctness checks.

## What Changes

- Without the eviction, the select bench runs the same launch sequence (the three warm-ups, then the timed launches, launch n reading key copy n mod copies into slot n) directly, with no CUDA events, then checks every slot and the counter as before.
- The warm-up count is a named constant shared by `time_us` and the select bench, so the untimed sequence and the slot buffer stay the length `time_us` runs.
- With the eviction, the row is unchanged.

## Impact

- Specs: gpu-verification (MODIFIED).
- Code: `src/verify.rs`.
- No kernel or plan changes.
