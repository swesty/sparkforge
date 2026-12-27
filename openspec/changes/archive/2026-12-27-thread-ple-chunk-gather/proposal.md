## Why

A 16,384-token prefill chunk of Flash Next needs 262,144 rows of the PLE n-gram table (16 heads per token). In disk mode that is 524,288 reads, two per row. The reader has one thread and waits for each batch of 256 reads before it submits the next. On spark-5 (GB10, driver 580.178.04) it takes 1.30 to 1.37 s with a cold page cache, measured 2026-12-27 on uniformly random rows. The target for the whole time to first token at 16K is 1.5 s.

The drive is not the limit: the same read split over 12 threads, each with its own ring, takes 0.35 to 0.36 s.

## What Changes

- The PLE reader can hold several rings and split a gather larger than one batch over that many threads.
- A decode-sized gather still runs on the caller's thread through one ring.
- `load-weights` gains `--gather-threads` (default 12), and admission counts every ring's workspace.

## Capabilities

### Modified Capabilities

- `weight-loading`

## Impact

`src/load_plan.rs`, `src/ple_io.rs`, and the `load-weights` timing. Expected GB10 effect, checked with `load-weights --gather-only --gather-tokens 16384`: the cold 16K gather falls from about 1.3 s to under 0.4 s.

## Non-goals

- Using the reader in `generate`. The batched Flash Next prefill does that when its kernels exist.
- Merging a row's weight and scale into one read, and reading ahead of the GPU.
