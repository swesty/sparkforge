## 1. Bench

- [x] 1.1 `evict_l2` returns false on `CUDA_ERROR_OUT_OF_MEMORY` and passes any other error on.
- [x] 1.2 The select row without an eviction runs and checks every launch, reports no time, and notes why.

## 2. Verification

- [x] 2.1 GB10: `verify --bench` passes with every select row noting keys from DRAM, timed as before.
- [x] 2.2 GB10: with only the eviction made to request 2^50 bytes (a real out-of-memory from the driver), every select row with keys passes untimed with the reason, and every later row runs; on the base revision the same change ends the run with the out-of-memory error.
