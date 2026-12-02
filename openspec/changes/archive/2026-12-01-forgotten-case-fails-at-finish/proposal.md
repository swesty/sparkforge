## Why

codex-review of PR #77 approved with three follow-ups on the shared-row coverage guard in `verify`. Each needs code that misuses the API on purpose; no shipped check reaches them.

- `fp:4155846ae2da`: #77 made finishing with an open `Case` a compile error and removed the runtime open-case check in `Rows::finish` as redundant. But `std::mem::forget(case)` is safe Rust: it ends the borrow without running the case's drop, so the case queues no failing rows and `finish` returns a table where an earlier case's row covers its kernels. This is a regression #77 introduced.
- `fp:94045a094931`: `Rows::launch` records the entry after the closure returns, into whatever case is open then. A closure that opens a case before returning credits its launch to that case.
- `fp:666e67d85bc1`: `Rows::launch` records the entry whenever the closure returns `Ok`, even if it never launched the function it was given.

## What Changes

- `Rows::finish` panics again if a case is still marked open, which now happens only when a case was forgotten instead of dropped.
- Each case opening advances a serial number. `Rows::launch` notes the open case when it starts and records the entry only if the same case is still open when the closure returns, so a launch outside any case, or one whose closure opens or ends a case, counts for none.
- The third finding is recorded as a known limit rather than fixed: the closure is trusted to launch the function it is given. A fix would need a launch path the caller cannot fake, a larger change than the risk warrants; `verify`'s 13 launch closures each build their launch from that function. A scenario and a test pin the behaviour so a later fix has to update them.

## Impact

- Specs: gpu-verification (MODIFIED "Every generated kernel is checked or fails verification": requirement text unchanged, three scenarios added).
- Code: `src/estimate.rs` (`Rows::launch`, `Rows::case`, `Rows::finish`), `tests/plan.rs`.
- No change to `verify`'s call sites, kernels, plans or timing.
