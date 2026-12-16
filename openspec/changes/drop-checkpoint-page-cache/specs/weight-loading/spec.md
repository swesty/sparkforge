## ADDED Requirements

### Requirement: Loads leave the checkpoint out of the page cache
On Linux, the checkpoint opener SHALL advise the kernel to drop each range of a Hugging Face blob from the page
cache once it has been hashed. The hybrid GPU copy SHALL do the same for each checkpoint range once it has been
copied, and for every shard when the copy ends. The advice MUST NOT fail a load. The read-back check and disk-mode
PLE gathers, which run after the copy, read through the cache.

#### Scenario: Verified blob
- **WHEN** a snapshot whose blob is fully in the page cache is opened
- **THEN** after the open, at most a quarter of the pages wholly inside its tensor remain cached (the header read after verification pulls a readahead window back in)

#### Scenario: Copy from a cold cache
- **WHEN** a hybrid checkpoint of plain files (no blobs to verify), none of it cached, is copied in resident or disk mode
- **THEN** at no write during the copy is more than a quarter of the checkpoint's pages cached, and after the copy none is

#### Scenario: Flash Next back to back on GB10
- **WHEN** `generate` runs Flash Next 20 times back to back on spark-5 (15 runs 30 s apart, then 5 runs 180 s apart) with nothing else on the GPU
- **THEN** the kernel log shows no `NV_ERR_NO_MEMORY` from the NVIDIA driver during those runs
