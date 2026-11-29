## Why

codex-review approved the QSA indexer tie and timing fixes with two follow-ups:

- `verify --bench` set the select output to a sentinel once before timing and read it once after. A timed launch that left the counter at 0 but skipped its output write went unseen, because the read found an earlier launch's selection.
- `qsa_select_smem_bytes` multiplied two u32 inputs in u64. 2^31 heads of dim 2^31 make 2^64 B: a debug build panicked, and a release build wrapped to 37,908 B, under the limit. The planner's note calls it before checking the head dim is 128.

## What Changes

- Every select launch in the bench, the three warm-ups included, writes its own output slot, each a sentinel first. The rotation counts each launch's slot with its keys toward 3 × L2. After timing, outside the timed region, every slot must be the selection and the counter 0.
- `qsa_select_smem_bytes` computes and returns u128, which holds every u32 input exactly.

## Impact

- Specs: gpu-verification (ADDED), kernel-planning (MODIFIED).
- Code: `src/plan.rs`, `src/verify.rs`, `tests/flash_next.rs`.
- No kernel changes.
