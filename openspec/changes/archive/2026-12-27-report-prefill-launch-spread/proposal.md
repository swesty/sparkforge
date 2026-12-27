# Proposal

## Why

`verify --bench` times each MXFP8 prefill kernel as the median of 7 launches and prints nothing about their spread. On
spark-5 launches of one kernel on the same data differ by up to a factor of two: these kernels slow down for a few ms in
every 20, and a launch is slow when it meets that window (probes:SHA-1353-prefill-bench-noise). Seven launches are few
enough for the median to be a slow one, and nothing in the row shows it.

## What Changes

- The quantizer and each MXFP8 GEMM are timed over 41 launches in place of 7, still one at a time after an L2 eviction.
- Their rows add the 10th and 90th percentiles of the launch times. The reported time stays the median.

## Non-goals

- Faster kernels, and hiding the slow launches: a prompt meets them too.
- Comparing two builds. That needs both in one process and is done by `compare.py` in sparkforge-probes.
- The BF16 and grouped NVFP4 prefill rows.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `gpu-verification`: the launch count and the printed spread of the MXFP8 prefill rows.

## Impact

- `src/verify.rs`; `knowledge/README.md`, `knowledge/bench-timing.md` and `knowledge/playbooks/prefill-gemm.md`.
