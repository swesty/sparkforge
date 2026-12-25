## Why

The QSA select bench evicts L2 by writing 72 MiB of zeros. The dirty lines that leaves are written back while the first timed launches run. In paired trials on spark-5 (sparkforge-probes `SHA-1319-select-flush`), the write flush reads higher than this change's flush by under 2% at 2,051 tokens (0.19 and 0.25 µs in two runs) and about 3% at 32K (1.18 and 0.84 µs). Timed in ninths, the excess is in the first launches, and reading twice gives the same time as reading once, so the read flush evicts the keys.

## What Changes

- The bench evicts L2 with a small kernel that reads 3 x L2 of other memory, in place of the memset.
- The eviction still reports out of memory as "not evicted", and the row then still runs untimed.
- Select times at 2,051 and 32K tokens from before this change are marked stale in the playbook.

Expected effect: the reported `qsa_index_select` time falls by about 0.2 µs at 2,051 tokens and 1 µs at 32K. Nothing in decode or prefill gets faster, because no kernel changes. Measured with `verify --bench` and the paired trials on spark-5.

## Non-goals

- Changing `qsa_index_select` or any other kernel.
- Changing how other benches rotate their weights out of L2.

## Impact

- Specs: gpu-verification (MODIFIED).
- Code: `src/verify.rs`.
