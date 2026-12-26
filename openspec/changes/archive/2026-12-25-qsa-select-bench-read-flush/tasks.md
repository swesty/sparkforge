## 1. Bench

- [x] 1.1 `evict_l2` reads 3 x L2 of uninitialised memory with a kernel compiled only for the bench, and still returns false on `CUDA_ERROR_OUT_OF_MEMORY`.
- [x] 1.2 The bench's comments and the select row's note describe the read.

## 2. Verification

- [x] 2.1 GB10: `verify --bench` on the Flash Next config passes, with every select row noting keys from DRAM.
- [x] 2.2 GB10: in paired trials, the new `evict_l2` has no slow start at 2,051 and 32K tokens and times both below the write flush.
- [x] 2.3 GB10: with only the eviction made to request 2^50 bytes, every select row with keys passes untimed with the reason, and every later row runs.

## 3. Knowledge pack

- [x] 3.1 `knowledge/playbooks/qsa-attention.md`: close the open question with the result, give new select times, and mark the old ones stale.
- [x] 3.2 Note the bench change where `docs/performance.md`, `docs/kernels.md` and `knowledge/model-history.md` list bench changes.
