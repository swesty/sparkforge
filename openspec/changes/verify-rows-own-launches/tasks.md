## 1. One accumulator

- [x] 1.1 `Rows` holds rows, covered entries, the open case's launches and abandoned rows; `push`, `case` and `launch` take `&self`; `finish(self, g, loaded)` takes no log. `Launches` is removed.
- [x] 1.2 `Case::push(case, err, us, gbs)` pushes into the accumulator the case was opened on.
- [x] 1.3 A `compile_fail` doctest shows `Rows::finish` cannot run while a `Case` borrows the rows, and a passing doctest shows an abandoned case's two failing rows after it ends.

## 2. Launches recorded under the function that ran

- [x] 2.1 `Bound::find(entry, find)` pairs an entry with `find(entry)`; `Rows::launch(&bound, |f| ...)` hands the closure that function and records that entry on `Ok`. `record` is private.
- [x] 2.2 `verify` looks up shared-row kernels with `bound` and launches all 13 through `launched(rows, &bound, |f| ...)`.
- [x] 2.3 Host tests use a fake engine (`FakeFn`): each launch gets its own entry's function, a failed launch hands back that function and is not recorded, and the case outcome follows. Mutations that each fail a test: `launch` recording a failed launch, `launch` recording nothing, the drop queueing no failing rows, `finish` ignoring them, a case keeping earlier launches, the open flag never set or never cleared, and `push` not marking the case pushed.

## 3. Verification

- [x] 3.1 GB10: the four shipped plans pass `verify` with the same row counts (at `0fc7217`: 51, 35, 30 and 21 rows, none failing, exit 0 each).

Runs: sparkforge-probes `runs/2026-12-02-SHA-949-*`.
