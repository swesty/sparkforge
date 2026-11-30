## 1. Bench

- [x] 1.1 Evict L2 after the select bench's setup, before the warm-ups.
- [x] 1.2 Index the key copies by the launch number counting the warm-ups.
- [x] 1.3 Note in the select row that its keys come from DRAM.

## 2. Verification

- [x] 2.1 GB10: `verify --bench` passes on Flash Next with every select row checked; times match the base revision.
- [x] 2.2 Nsight Compute (application replay, no cache control): every context-5 warm-up and timed launch misses L2 on its 8 key sectors; the base revision's first three timed launches hit. A kernel-warmed key copy hits without the eviction and misses with it.
