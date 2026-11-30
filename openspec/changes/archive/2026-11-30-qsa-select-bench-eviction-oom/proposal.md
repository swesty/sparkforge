## Why

codex-review approved the change that makes the QSA select bench read its keys from DRAM, with one follow-up. The bench evicts L2 by allocating and zeroing a 3 x L2 scratch buffer (about 72 MB on the GB10) while the key copies and output slots are live. If the driver has no memory for that buffer, the `?` returned the out-of-memory error out of `qsa_indexer`, so the row reported nothing and `verify` stopped, although the row's correctness checks need no eviction.

## What Changes

- The eviction goes through a helper, `evict_l2`, that reports an out-of-memory failure as "not evicted" instead of an error. Any other driver error still ends the run.
- Without the eviction, the select row still runs its warm-up and timed launches and checks every launch's output slot and the counter, but reports no time, and its note says why: a time over keys that setup may have left in L2 is not the DRAM read the bench models.

## Impact

- Specs: gpu-verification (ADDED).
- Code: `src/verify.rs`.
- No kernel or plan changes.
