## Why

`sparkforge verify` could report every row passing while a generated kernel was never checked. Most per-kernel checks in `src/verify.rs` start with a kernel lookup that returns `Ok(())` with no row when it fails, and the lookup fails both when the kernel isn't `generated` (an honest skip) and when it is generated but `Engine::func` has no function for it (a bug). A renamed entry, a manifest and plan that disagree, or a load that drops a function would make a kernel's check disappear from the table, and the run would still report no failures. codex-review found this for `gdn_recurrence` on PR #38, which fixed only that check.

## What Changes

- Every verify row records its kernel name as checked. A row named for more than one kernel (`attn_decode (split+combine)`, `moe layer`) also records the entries it launched, in the same call that appends the row (`estimate::Rows::push_covering`), so no entry counts as checked without its row.
- After every check has run, each kernel with status `generated` that no check covered gets a failing row naming it: "generated, but not loaded" when the engine has no function for it, otherwise "generated, but no check ran".
- `codegen::unchecked_kernels` computes that list from the manifest and the checked set, `codegen::unchecked_rows` builds the failing rows, and `estimate::Rows::finish` appends them; `verify::run` records its rows through `estimate::Rows`, so the whole path is tested on the host. `verify::run` itself needs a CUDA engine, so the end-to-end case is a GB10 run with one check made to skip its row.
- The per-site `return Ok(())` lookups stay as they are: the final guard covers every one of them.

## Impact

- Specs: gpu-verification (ADDED).
- Code: `src/codegen.rs`, `src/verify.rs`, `tests/plan.rs`.
- No kernel, plan or timing changes.
