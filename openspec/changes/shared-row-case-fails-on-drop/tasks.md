## 1. A case owns its row

- [x] 1.1 `Launches::case(names, kernel, case)` opens a case naming its row's kernels, label and case; `Case::push(rows, case, err, us, gbs)` pushes the row only when each named kernel has a launch recorded since the case opened.
- [x] 1.2 A case dropped without pushing its row records a failing row for each kernel it names; `Rows::finish(launches, g, loaded)` appends them before the unchecked-kernel rows.
- [x] 1.3 Opening a case while another is open panics, and so does `Rows::finish` with a case open (codex-review `fp:557d84a16936`).
- [x] 1.4 `Rows::push_shared`, `Rows::push_launched` and `Launches::take` are private; `tests/plan.rs` uses only `Launches::case` and `Case::push`.
- [x] 1.5 `verify` opens a case for each decode attention sequence length and for each MoE path after its lookups, and pushes each shared row through `Ctx::push_case`.
- [x] 1.6 Host tests: seq 1 pushes, seq 1000 launches only the split and drops, and both kernels fail for seq 1000; an abandoned case's launches do not count for the next case; launches before a case opens do not count; nested cases panic. Each of these mutations fails a test: the drop pushing no failing rows, `finish` ignoring them, `push` not marking the case pushed, opening a case not emptying the record, the open flag never set or never cleared, and `record` counting a failed launch.
- [x] 1.7 A rejected `Case::push` fails every kernel its case names, not only those without a recorded launch, so a case either pushes its row or fails all its kernels (codex-review `fp:32895ce8bd99`).

## 2. Verification

- [x] 2.1 GB10: the four shipped plans pass `verify` with no failing or unchecked kernel: Llama 3.1 8B, Qwen3-30B-A3B BF16, Qwen3-30B-A3B NVFP4 and Flash Next NVFP4 (at `c200a8f`: 51, 35, 30 and 21 rows, the same counts as before this change).
- [x] 2.2 GB10: with the seq 1000 decode attention case ending (by `continue`) after launching only `attn_decode_split`, Llama 3.1 8B `verify` exits non-zero with failing rows for both kernels naming the seq 1000 case (at `c200a8f`: exit 1, two checks above tolerance). The same injection on the previous code (`a117a7b`) exits 0 with no failing row.
- [x] 2.3 GB10: after 1.7, the four shipped plans still pass `verify` with the same row counts (at `f021cfd`: 51, 35, 30 and 21 rows, none failing, exit 0 each).

Runs: sparkforge-probes `runs/2026-12-01-SHA-928-*`.
