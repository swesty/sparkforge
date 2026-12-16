## ADDED Requirements

### Requirement: Loads leave the checkpoint out of the page cache
On Linux, the checkpoint opener SHALL advise the kernel to drop each range of a Hugging Face blob from the page
cache once it has been hashed. The hybrid GPU copy and its read-back check SHALL do the same for each checkpoint
range once it has been used, and for every shard when each ends. The advice MUST NOT fail a load. Disk-mode PLE
gathers, which run after the load, read through the cache.

#### Scenario: Verified blob
- **WHEN** a snapshot whose blob is fully in the page cache is opened
- **THEN** after the open, at most a quarter of the pages wholly inside its tensor remain cached (the header read after verification pulls a readahead window back in)

#### Scenario: Copy from a cold cache
- **WHEN** a hybrid checkpoint of plain files (no blobs to verify), none of it cached, is copied in resident or disk mode with a 1 MiB prefetch window, then read back
- **THEN** at no write during the copy is more than a quarter of the checkpoint's pages cached, and after the copy and after the read-back none is

#### Scenario: Flash Next back to back on GB10
- **WHEN** `generate` runs Flash Next 20 times back to back on spark-5 (15 runs 30 s apart, then 5 runs 180 s apart) with nothing else on the GPU
- **THEN** the kernel log shows no `NV_ERR_NO_MEMORY` from the NVIDIA driver during those runs

### Requirement: The copy and the read-back read ahead
Since the hybrid GPU copy and its read-back check find the checkpoint on disk rather than cached, each SHALL ask the
kernel (`POSIX_FADV_WILLNEED` on Linux) to read up to 1 GiB ahead of it, in the order it reads the checkpoint. The
advice MUST NOT fail a load.

#### Scenario: Flash Next startup time on GB10
- **WHEN** the back-to-back `generate` runs of "Loads leave the checkpoint out of the page cache" are timed on spark-5
- **THEN** the checkpoint open, copy and read-back times are reported with the run, against main's wall time per run
