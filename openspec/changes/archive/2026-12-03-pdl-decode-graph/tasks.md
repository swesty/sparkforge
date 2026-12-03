# Tasks

## 1. Codegen

- [x] 1.1 PDL helpers (`pdl_entry`, `pdl_wait`, `pdl_launch_dependents`, `prefetch_l2`) and `pdl_entry()` at the start of every Flash Next decode kernel. `Generated.pdl` is read from the source. Verified by `cargo test --test flash_next` (`every_flash_next_decode_launch_waits_for_its_predecessor_first`; `a_commented_out_wait_gets_no_programmatic_edge`: a wait inside a `//` or `/* */` comment neither lists the kernel nor passes the ordering check).
- [x] 1.2 HyperConnection down and up load their weight slices before the wait, and the MXFP8 and BF16 GEMVs prefetch their CTA's rows into L2 before it. The same test checks that nothing but weights is named before the wait in these kernels, and that every other kernel waits first.

## 2. Runtime

- [x] 2.1 `bind` copies `Generated.pdl` onto each `Launch`. `DecodeGraph::capture` adds a programmatic edge per listed launch after the first (which has no predecessor) through `cuStreamUpdateCaptureDependencies_v2` and checks the edge count. `generate --no-pdl` captures plain edges. Verified by `cargo test` and `cargo check --features cuda`.

## 3. GB10 verification

- [x] 3.1 `sparkforge verify configs/qwen3.8-flash-next-nvfp4.json --bench` on spark-5 passes with PDL in the code. Runs: sparkforge-probes `runs/2026-12-01-SHA-948-verify-pdl-entry` and `runs/2026-12-01-SHA-948-verify-pdl-prefetch`.
- [x] 3.2 Full model on spark-5 at position 4096, against the same build with `--no-pdl`: 29.88 tok/s against 29.35 and 29.42. In the node-level traces, the mean step span is 33.33 ms against 34.21, and 524 of 525 kernels per step start before their predecessor ends. Greedy tokens are identical in every run. Runs: sparkforge-probes `runs/2026-12-0{1,2}-SHA-948-pdl-*`.

## Workflow follow-up

- After the PR merges: `openspec archive pdl-decode-graph`.
