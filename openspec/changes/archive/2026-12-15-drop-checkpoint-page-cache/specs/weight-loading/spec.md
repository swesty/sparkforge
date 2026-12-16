## ADDED Requirements

### Requirement: Loads leave the checkpoint out of the page cache
On Linux, the checkpoint opener SHALL advise the kernel to drop each range of a Hugging Face blob from the page
cache once it has been hashed. The hybrid GPU copy and its read-back check SHALL do the same for each checkpoint
range once it has been used, and for every shard when each ends, also when it fails. The advice MUST NOT fail a
load or replace its error. Disk-mode PLE gathers, which run after the load, read through the cache.

#### Scenario: Verified blob
- **WHEN** a snapshot whose blob is fully in the page cache is opened
- **THEN** after the open, at most a quarter of the pages wholly inside its tensor remain cached (the header read after verification pulls a readahead window back in)

#### Scenario: Copy from a cold cache
- **WHEN** a hybrid checkpoint of plain files (no blobs to verify), none of it cached, is copied in resident or disk mode with a 1 MiB prefetch window, then read back
- **THEN** at no write during the copy is more than a quarter of the checkpoint's pages cached, and after the copy and after the read-back none is

#### Scenario: Staging smaller than a page
- **WHEN** the same checkpoint is copied in resident mode through a 4 KiB staging buffer, so no part of a table shard (which starts mid-page) holds a whole page
- **THEN** at no write is more than a quarter of its pages cached: a tensor copied in parts is released from its start up to what has been copied

#### Scenario: Failed copy or read-back
- **WHEN** a copy fails at its third allocation, or a read-back finds a mismatch in its first buffer, after the read-ahead asked for the whole checkpoint and it was read
- **THEN** the load returns that error, and none of the checkpoint stays cached

#### Scenario: Flash Next back to back on GB10
- **WHEN** `generate` runs Flash Next 20 times back to back on spark-5 (15 runs 30 s apart, then 5 runs 180 s apart) with nothing else on the GPU
- **THEN** the kernel log shows no `NV_ERR_NO_MEMORY` from the NVIDIA driver during those runs

### Requirement: The copy and the read-back read ahead
Since the hybrid GPU copy and its read-back check find the checkpoint on disk rather than cached, each SHALL ask the
kernel (`POSIX_FADV_WILLNEED` on Linux) to read up to 1 GiB ahead of it, in the order it reads the checkpoint. The
bytes asked for MUST never exceed the bytes the pass has started reading by more than the window. The advice MUST
NOT fail a load.

#### Scenario: Window bound
- **WHEN** a pass reads a tensor of 64 MiB + 3 bytes, a 2 GiB tensor and a 5-byte tensor 1 MiB at a time, with a 1 MiB or a 1 GiB window
- **THEN** after every step the bytes asked for are at most the bytes read plus the window, and by the end every byte has been asked for once

#### Scenario: Flash Next startup time on GB10
- **WHEN** the back-to-back `generate` runs of "Loads leave the checkpoint out of the page cache" are timed on spark-5
- **THEN** the checkpoint open, copy and read-back times are reported with the run, against main's wall time per run
