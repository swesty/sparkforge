## 1. Changes

- [x] 1.1 `Rows::finish` panics if a case is still marked open (a forgotten case); `a_forgotten_case_fails_at_finish` covers it (codex-review `fp:4155846ae2da`).
- [x] 1.2 `Rows::case` advances a serial number, and `Rows::launch` records only when the case open at the launch's start is still open at its end; `a_launch_counts_only_for_the_case_it_started_in` covers a launch outside any case, a closure that opens a case, and one that ends a case and opens another (codex-review `fp:94045a094931`).
- [x] 1.3 A closure that returns `Ok` without launching is recorded as a known limit in the `Rows::launch` docs, a scenario, and a test that pins it (codex-review `fp:666e67d85bc1`).
- [x] 1.4 Mutations that each fail a test: `finish` without its assert, `launch` ignoring a case change, the serial never advancing, and `launch` comparing only the open flag.

## 2. Verification

- [ ] 2.1 GB10: the four shipped plans pass `verify` with the same row counts (51, 35, 30 and 21).
