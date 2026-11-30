## 1. Bench checks

- [x] 1.1 The BF16, F9 and composed layer paths seed their outputs before timing and check the final timed launch's outputs and counters before the reruns.
- [x] 1.2 The F9 path seeds `sg` before the repeat launch, timing and each rerun, and compares its bits with set 0's.
- [x] 1.3 `moe::low_row` returns an error for a row that would not be finite or would miss the lowering guarantee.

## 2. Verification

- [x] 2.1 Host tests: x = [1.0] with bound 2^127 is refused, bound 2^126 gives -2^127; the smallest normal x; nonfinite x and bounds are refused.
- [x] 2.2 GB10: `verify --bench` passes on Flash Next, Qwen3-30B-A3B, its top-1 and 4-expert variants, the composed width-672 variant and Llama 3.1 8B. Suppressing set 1's `sg` write fails the F9 row naming set 1; zeroing the final timed launch's output fails the BF16, F9 and composed rows. Both mutations pass on the base revision.
