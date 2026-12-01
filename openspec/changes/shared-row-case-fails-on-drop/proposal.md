## Why

codex-review of PR #67 approved with two follow-ups on the shared-row coverage guard in `verify`:

- `fp:b8f69a7d30d9`: a shared-row case that ends before pushing its row (a return, a `continue`) only clears its launch record. If an earlier case's row already covered the same kernels, nothing reports that the later case never checked them. Example: seq 1 launches both decode attention kernels and pushes its row; seq 1000 launches only `attn_decode_split` and exits early; `attn_decode_combine` stays covered by the seq 1 row and `verify` can exit 0.
- `fp:187327b3b2d6`: `Rows::push_shared(names, launched, row)` is public and takes caller-supplied names as launch evidence, so new code could pass looked-up names instead of recorded launches.

No shipped check takes either path: every case reaches its row push, and every caller goes through recorded launches. This closes gaps in a safeguard.

## What Changes

- A shared-row case knows its row: `Launches::case(names, kernel, case)` names the kernels the row covers, its label and its case. `Case::push(rows, ...)` is the only way to push a shared row, and takes the launches recorded since the case opened as its evidence.
- A case dropped without pushing its row leaves a failing row for each kernel it names, which `Rows::finish` appends. An earlier case's row covering those kernels does not hide it.
- Cases do not nest: opening one while another is open panics, since each empties the shared record. `Rows::finish` also panics while a case is open, since that case's failing rows would arrive after the table was built.
- A case whose `Case::push` is rejected (a named kernel has no recorded launch) fails every kernel it names, not only the ones without a launch (codex-review of PR #71, `fp:32895ce8bd99`). A case either pushes its row or fails all its kernels, whichever way it ends.
- `Rows::push_shared`, `Rows::push_launched` and `Launches::take` become private; `Rows::finish` takes the `Launches`.
- The requirement says a shared row is pushed only by its case, covers only the kernels whose launches that case recorded (codex-review of PR #70, `fp:12cbf88a5fe5`: the archived text had dropped this, so a shared row's label could be read as covering a kernel), and that a case that does not push its row fails each kernel it names. "A row covers the kernel it is named for" now applies only to one-kernel rows. The scenario "A case ends without its row" now expects both kernels to fail for the abandoned case; "A case's launches end with it" keeps the old scenario's check, and "Shared-row cases do not nest" is added.

## Impact

- Specs: gpu-verification (MODIFIED "Every generated kernel is checked or fails verification").
- Code: `src/estimate.rs`, `src/verify.rs` (four case sites and `Ctx::push_case`), `tests/plan.rs`.
- No kernel, plan or timing changes.
