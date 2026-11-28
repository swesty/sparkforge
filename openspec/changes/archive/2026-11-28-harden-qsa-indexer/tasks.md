## 1. CPU reference and kernel

- [x] 1.1 `qsa::scores` keeps a NaN dot product through the ReLU; host test from a NaN key to the selection.
- [x] 1.2 `qsa::pool`: f32 adds in position order and an f32 divide; `qsa_index_prep` uses `add.rn.f32` and `div.rn.f32`; host tests for the cancelling and subnormal cases.

## 2. Planning

- [x] 2.1 `QsaIndexerPlan.select_smem_bytes` and the limit min(48 KiB, `smem_per_block_optin`), with a note; tests for a 16 KiB target and 24 index heads.
- [x] 2.2 `hybrid_ctx_bytes` scans completed groups and gathers min(groups, budget) × ratio plus trailing tokens; tests at 3, 5, 32,768 and 32,771.

## 3. Verification

- [x] 3.1 Prep windows and the timed launch bounded by the cache's groups; the cancelling group checked exactly.
- [x] 3.2 The top tie planted first, then a three-way cutoff tie on groups below the cutoff; the GPU's scores must show it straddling the cutoff.
- [x] 3.3 The counter must be 0 after each launch; the repeat launch writes over a sentinel.
- [x] 3.4 GB10: Flash Next `verify --bench` passes; 4, 8 and 12 maximum positions pass with and without `--bench`; the counter-reset (context 1, last context), higher-id tie and f64-pooling mutations fail.
