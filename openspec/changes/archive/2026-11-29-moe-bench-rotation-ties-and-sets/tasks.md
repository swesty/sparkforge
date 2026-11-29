## 1. Rotation

- [x] 1.1 `moe::cutoff_ties`, `moe::bench_sets`, `moe::swap_rows` and `moe::low_row`.
- [x] 1.2 The layer fixture plants a cutoff tie and lowers every tied expert before the bench sets are built.
- [x] 1.3 Each bench set reruns over sentinels after the timed launches, with its outputs and counters checked, on the BF16, F9 and composed paths.

## 2. Verification

- [x] 2.1 Host tests: a cutoff tie (top 1, and top 2 with signed zeros) breaks the swapped routing until the tied experts are lowered; the sets are disjoint; the low row's logit is exact and below the bound.
- [x] 2.2 GB10: `verify --bench` passes on Flash Next, Qwen3-30B-A3B, its top-1 and 4-expert variants, the composed width-672 variant and Llama 3.1 8B. Without the lowering, Flash Next's rotation aborts. Suppressing one rotated set's output write fails the F9 and BF16 layers.
