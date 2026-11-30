## 1. Bench

- [x] 1.1 The select bench without an eviction runs its launches without `time_us` or any CUDA event, then checks every slot and the counter.
- [x] 1.2 `time_us`'s warm-up count is a named constant the select bench uses for its slots and its untimed launches.

## 2. Verification

- [x] 2.1 GB10: `verify --bench` passes with every select row noting keys from DRAM, timed as before.
- [x] 2.2 GB10: with the eviction made to fail out of memory and `time_us` made to fail while a select row is unevicted, every select row with keys passes untimed and the later rows run; on the base revision the same change ends the run with the injected timing error.
