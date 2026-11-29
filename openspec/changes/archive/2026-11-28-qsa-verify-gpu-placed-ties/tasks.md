## 1. Fixes

- [x] 1.1 `qsa_select_smem_bytes` in u64; test 8,388,608 index heads in debug and release (the plan has no indexer and the note gives 4,295,005,204 B).
- [x] 1.2 Ties placed by the GPU's measured scores; the straddle check stays on the final scores.
- [x] 1.3 Sentinel output before timing; counter and output checked after timing.
- [x] 1.4 Subnormal pooling test from exact bf16 bits.

## 2. Verification

- [x] 2.1 GB10: Flash Next `verify --bench` passes on seeds 24301, 1, 3, 5 and 7; 4, 8 and 12 maximum positions pass with and without `--bench`.
- [x] 2.2 Mutations fail: the reset skipped on one timed launch, ties to the higher id; on the host, a pool that flushes subnormals and u32 shared-memory math.
