## Why

codex-review of PR #71 approved with follow-ups on the shared-row coverage guard in `verify`. Each needs code that misuses the API on purpose; no shipped check reaches them.

- `fp:7661b6388c57`, `fp:7763190038da`: an abandoned case queues its failing rows on the `Launches` it was opened on, but `Rows::finish(launches, ...)` drains whichever `Launches` it is given. Seq 1 pushes its attention row, seq 1000 is dropped after launching only `attn_decode_split`, and `finish` with a fresh `Launches` loses the seq 1000 rows; seq 1's row still covers both kernels, so the table passes.
- `fp:3feedfe65ec6`, `fp:ffc8b30b79e2`: `Launches::record(entry, launch)` takes the entry name and the launch result separately, so the split's successful launch could be recorded as `attn_decode_combine`, and the case would push a row for a kernel that never ran.

## What Changes

- One accumulator: `Rows` holds the result rows, the covered entries, the open case's launch record and the abandoned cases' rows. `Launches` is removed. `Rows::case` opens a case on it, `Case::push(case, err, us, gbs)` pushes into it, and `Rows::finish(self, g, loaded)` consumes it with no log argument. An open `Case` borrows the `Rows`, so finishing with a case open no longer compiles (a `compile_fail` doctest), replacing the runtime panic.
- A launch is recorded under the function that ran: `Bound::find(entry, find)` pairs an entry with the function the engine has for it, and `Rows::launch(&bound, |f| ...)` hands the closure that function and records that entry if the launch returns `Ok`. The raw `record` is private. In `verify`, `bound(g, e, entry)` looks up shared-row kernels and `launched(rows, &bound, |f| s.launch_builder(f)...)` replaces the old `launched(log, k, s.launch_builder(f)...)`, at all 13 call sites.
- The requirement says a shared row needs a recorded launch of each kernel's own function. "Rows are finished with a case open" now expects a compile error; "Cases, launches and rows are one accumulator" and "A launch is recorded under the function that ran" are added.

## Impact

- Specs: gpu-verification (MODIFIED "Every generated kernel is checked or fails verification").
- Code: `src/estimate.rs` (`Bound`, `Rows`, `Case`), `src/verify.rs` (`Ctx`, `bound`, `launched`, 13 launch sites, `run`), `tests/plan.rs`.
- No kernel, plan or timing changes; launches, arguments and launch configs are unchanged.
