## Why

codex-review approved the QSA indexer (PR #32) with 10 findings across two cycles, 7 of them distinct (SHA-843). Each lets `verify`, a CPU reference or the planner give a wrong answer on an unusual plan or input: small caches overrun in `verify`, the select kernel's shared memory is never checked, the planted cutoff tie can fall outside the selection, a repeat launch that selects nothing can pass, the CPU reference drops NaN scores and pools in f64 while the kernel pools in f32, and the decode estimate overcounts the indexer scan and the KV gather.

## What Changes

- `verify` bounds its prep windows and timed launch by the cache's groups, checks an exactly cancelling group, plants a cutoff tie the selection can only take part of (checked on the GPU's scores), requires the counter to be 0 after every launch, and fills the output with a sentinel before the repeat launch.
- `qsa_index_prep` pools with IEEE-rounded f32 adds and divide that keep subnormals, and the CPU reference pools the same way; the CPU score's ReLU keeps NaN.
- `plan_qsa_indexer` records `select_smem_bytes` and leaves the indexer planned, with a note, when it exceeds min(48 KiB, the target's per-block limit).
- The hybrid context estimate scans completed groups only and gathers the positions the selection returns.

## Impact

- Specs: kernel-codegen, kernel-planning, gpu-verification (MODIFIED).
- Code: `src/qsa.rs`, `src/codegen.rs` (prep pooling), `src/plan.rs`, `src/verify.rs`, `tests/qsa.rs`, `tests/flash_next.rs`.
- The bundled Flash Next plan still generates both indexer kernels; its 32K estimate drops by 3 gathered tokens per layer.
