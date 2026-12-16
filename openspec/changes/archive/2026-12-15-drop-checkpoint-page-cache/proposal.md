## Why

On GB10, GPU memory is system RAM. Flash Next's startup reads the whole 100 GB checkpoint twice: once to check
each Hugging Face blob against its SHA-256 name, and again to copy about 77 GB of it to the GPU. Linux keeps
what it reads in the page cache, so when the copy starts, about 100 GB of the 128 GB is cache and free memory
falls to about 2 GB while the driver allocates. The NVIDIA driver (580.178.04) then fails some of its own
allocations (`NV_ERR_NO_MEMORY`) instead of waiting for reclaim. When the failure lands on a CUDA context's
buffers, the run dies with `CUDA_ERROR_OUT_OF_MEMORY` (2 of 58 runs in the SHA-942 series; driver errors in
12 of 20 back-to-back runs on spark-5, SHA-1269).

## What Changes

- After hashing each chunk of a blob, the checkpoint opener tells the kernel it will not need those pages
  again (`posix_fadvise(POSIX_FADV_DONTNEED)` on Linux).
- The hybrid GPU copy does the same for each checkpoint range once it has been copied, and for every shard when it
  ends: the kernel drops only whole page-cache folios, so the folios a tensor's edge cuts through outlive the
  per-range advice.
- The read-back check drops what it reads the same way.
- The copy and the read-back then read from disk, so both ask the kernel to read up to 1 GiB ahead of them
  (`POSIX_FADV_WILLNEED`, in their own order). Without that, the first spark-5 run with the fix opened the checkpoint
  in 12.1 s, copied in 31.6 s and read back in 20.5 s (72.8 s per run against 42-45 s on main).
- The advice is best effort: a failure never fails a load.

## Capabilities

### Modified Capabilities

- `weight-loading`

## Impact

`src/weights.rs` (blob verification, new `Checkpoint::release`, `prefetch` and `release_all`), `src/load_plan.rs`
(the copy and the read-back, new `load_prefetching`),
and `generate`, which now prints the checkpoint open and weight copy times. Disk-mode
PLE gathers still read through the cache. A load reads from disk what the previous run's cache would have held, so
load time may grow; SHA-1269 measures it.
