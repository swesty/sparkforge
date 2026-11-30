## Why

codex-review approved the QSA select bench's per-launch output slots with one follow-up. The 3 x L2 rotation counts each launch's 8,204 B output slot with its keys, so at context 5 (one group, 256 B of keys) the 8,925 key copies total about 2.3 MB and fit in L2, right after setup wrote them. The timed key reads could then be L2 hits, while the bench models decode reading every layer's cache from DRAM.

Nsight Compute on spark-5 showed the bias is narrower than that, but real: on the base revision the first three timed launches re-read the copies the three warm-ups had just read and hit L2 (0 key-sector misses), and whether the warm-ups themselves hit depended on what setup left in L2; the later launches missed the 8 key sectors.

## What Changes

- After setup and before the warm-ups, the bench evicts L2 by writing 3 x L2 of zeros over a scratch buffer.
- Launch n, counting the warm-ups, reads key copy n mod copies, so no timed launch re-reads a copy a warm-up just read. Each key read is its copy's first since the eviction, or follows a full rotation of 3 x L2.
- The per-launch output slots and their check are unchanged. The select row notes that its keys come from DRAM.

## Impact

- Specs: gpu-verification (ADDED).
- Code: `src/verify.rs`.
- No kernel or plan changes.
