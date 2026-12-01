## Why

The gpu-verification requirement "Every generated kernel is checked or fails verification" says a row named for several kernels covers only the kernels its check "found and launched". The code checked only "found": `Ctx::push_shared` passed the entries `kernel()` returned, and nothing recorded whether the check then dispatched each one (codex-review of PR #64, findings `fp:b14f1aba3bdc` and `fp:a9ceec961f9a`). A decode attention check that found both kernels, launched only `attn_decode_split`, and pushed `attn_decode (split+combine)` would count `attn_decode_combine` as checked, and `verify` could exit 0.

No shipped check does that today; each launches every kernel it found before pushing its row. The gap is that a later edit skipping a dispatch, for example behind a condition, would still pass the coverage guard.

## What Changes

- `estimate::Launches` records a kernel entry when its launch returns success (`Launches::record(entry, result)`). `Rows::push_launched(names, launches, row)` takes the record, emptying it, and pushes the shared row only when every kernel in `names` is in it; otherwise the row is dropped and each named kernel fails at the end.
- `verify::run` owns one `Launches`, and `Ctx` holds a reference to it so a check's launch closures can record without borrowing the `Ctx`. The 13 launches of kernels behind a shared row record through it: decode attention's split and combine, the BF16 MoE path's gate/up and down (including the slot-order launch), the F9 path's gate/up and down, and the composed path's six kernels. `Ctx::push_shared` no longer takes the looked-up entries.
- The requirement says the launches are recorded where each one returns and that each shared row needs launches of its own. A new scenario covers a kernel found but not launched.
- A launch site behind a shared row that forgets to record makes its row drop and its kernels fail, so the omission is loud rather than silent.

## Impact

- Specs: gpu-verification (MODIFIED).
- Code: `src/estimate.rs` (`Launches`, `Rows::push_launched`), `src/verify.rs` (`Ctx`, `Ctx::push_shared`, the 13 launches and four call sites), `tests/plan.rs`.
- No kernel, plan or timing changes. A recorded launch adds one set lookup on the host per launch, plus one allocation the first time an entry is recorded after a shared row.
