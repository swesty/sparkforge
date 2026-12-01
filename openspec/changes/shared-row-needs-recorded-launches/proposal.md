## Why

The gpu-verification requirement "Every generated kernel is checked or fails verification" says a row named for several kernels covers only the kernels its check "found and launched". The code checked only "found": `Ctx::push_shared` passed the entries `kernel()` returned, and nothing recorded whether the check then dispatched each one (codex-review of PR #64, findings `fp:b14f1aba3bdc` and `fp:a9ceec961f9a`). A decode attention check that found both kernels, launched only `attn_decode_split`, and pushed `attn_decode (split+combine)` would count `attn_decode_combine` as checked, and `verify` could exit 0.

No shipped check does that today; each launches every kernel it found before pushing its row. The gap is that a later edit skipping a dispatch, for example behind a condition, would still pass the coverage guard.

## What Changes

- `estimate::Launches` records a kernel entry when its launch returns success (`Launches::record(entry, result)`). Each shared-row case opens with `Launches::case()`, a guard that empties the record when the case opens and again when it ends, so launches from a case that ended without its row never count for the next one (codex-review of this change, `fp:5d3a30a5e787`). `Rows::push_launched(names, launches, row)` takes the record, emptying it, and pushes the shared row only when every kernel in `names` is in it. Otherwise the row is dropped and each named kernel without a recorded launch gets a failing row at once, so an earlier case's row covering the same kernel does not hide it (codex-review of this change, `fp:a913ca455825`); the launched ones fail at the end unless another row covers them.
- `verify::run` owns one `Launches`, and `Ctx` holds a reference to it so a check's launch closures can record without borrowing the `Ctx`. The 13 launches of kernels behind a shared row record through it: decode attention's split and combine, the BF16 MoE path's gate/up and down (including the slot-order launch), the F9 path's gate/up and down, and the composed path's six kernels. `Ctx::push_shared` no longer takes the looked-up entries. A launch that returns an error stops `verify` with an error naming the kernel (`launching <entry>`), as every other launch error does, rather than becoming a row (`fp:98e9a86d8a97`).
- The requirement says the launches are recorded where each one returns and that each shared row needs launches of its own. New scenarios cover a kernel found but not launched, a later case lacking a launch after an earlier case passed, a case that ends without its row, and a launch that returns an error.
- A launch site behind a shared row that forgets to record makes its row drop and its kernels fail, so the omission is loud rather than silent.

## Impact

- Specs: gpu-verification (MODIFIED).
- Code: `src/estimate.rs` (`Launches`, `Rows::push_launched`), `src/verify.rs` (`Ctx`, `Ctx::push_shared`, the 13 launches and four call sites), `tests/plan.rs`.
- No kernel, plan or timing changes. A recorded launch adds one set lookup on the host per launch, plus one allocation the first time an entry is recorded after a shared row.
