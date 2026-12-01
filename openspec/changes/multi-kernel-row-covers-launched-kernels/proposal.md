## Why

codex-review of the archive PR #63 (finding `fp:5961adc4f2d6`) found that the gpu-verification scenario "Rows named for several kernels" counts every kernel a shared row names as checked whenever the row is pushed. It doesn't require that the check found and launched each of them. A check that found `attn_decode_split`, failed to find `attn_decode_combine`, and still pushed `attn_decode (split+combine)` would match that scenario while leaving `attn_decode_combine` without a failing row.

The code can't do that today: decode attention and every MoE layer path return without a row when any of their lookups fails. Only the spec text and the type of `Ctx::push_covering` (plain strings) allowed it.

## What Changes

- The requirement states that a shared row covers only the kernels its check found and launched, and that a check which finds only some of them pushes no shared row.
- A new scenario covers a partial lookup failure: `attn_decode_combine` gets a failing row and `verify` exits non-zero.
- `Ctx::push_covering` in `src/verify.rs` takes the `&KernelEntry` values that `kernel()` returned instead of names, so a kernel whose lookup failed cannot be covered.

## Impact

- Specs: gpu-verification (MODIFIED).
- Code: `src/verify.rs` (`push_covering` and its four call sites), `tests/plan.rs`.
- No kernel, plan or timing changes.
