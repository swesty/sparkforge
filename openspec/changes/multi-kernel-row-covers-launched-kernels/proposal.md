## Why

codex-review of the archive PR #63 (finding `fp:5961adc4f2d6`) found that the gpu-verification scenario "Rows named for several kernels" counts every kernel a shared row names as checked whenever the row is pushed. It doesn't require that the check found and launched each of them. A check that found `attn_decode_split`, failed to find `attn_decode_combine`, and still pushed `attn_decode (split+combine)` would match that scenario while leaving `attn_decode_combine` without a failing row.

The code can't do that today: decode attention and every MoE layer path return without a row when any of their lookups fails. Only the spec text and the type of `Ctx::push_covering` (plain strings) allowed it.

## What Changes

- The requirement states that a shared row covers only the kernels its check found and launched, and that a check which finds only some of them pushes no shared row.
- A new scenario covers a partial lookup failure: `attn_decode_combine` gets a failing row and `verify` exits non-zero.
- Shared rows go through `estimate::Rows::push_shared(names, found, row)`, which appends the row and covers exactly the kernels in `names` only when every one was found, and otherwise drops it so each named kernel fails at the end. The row's own label covers nothing. In `src/verify.rs`, `Ctx::push_shared` passes the `&KernelEntry` values `kernel()` returned as `found`, so a kernel whose lookup failed is never among them. Each check launches every kernel it found before pushing its row; dispatch itself is not recorded.

## Impact

- Specs: gpu-verification (MODIFIED).
- Code: `src/estimate.rs` (`Rows::push_shared`), `src/verify.rs` (`Ctx::push_shared` and its four call sites), `tests/plan.rs`.
- No kernel, plan or timing changes.
