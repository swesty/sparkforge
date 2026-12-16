## ADDED Requirements

### Requirement: Loads leave the checkpoint out of the page cache
On Linux, the checkpoint opener SHALL advise the kernel to drop each range of a Hugging Face blob from the page
cache once it has been hashed, and the hybrid GPU copy SHALL do the same for each checkpoint range once it has
been copied. The advice MUST NOT fail a load. The read-back check and disk-mode PLE gathers are not covered.

#### Scenario: Verified blob
- **WHEN** a snapshot whose blob is fully in the page cache is opened
- **THEN** after the open, at most the pages holding the blob's header remain cached

#### Scenario: Copied tensors
- **WHEN** a hybrid checkpoint of plain files (no blobs to verify), fully in the page cache, is copied in disk mode
- **THEN** after the copy, no page lying wholly inside a copied tensor remains cached, while the PLE table shards, which disk mode does not copy, stay cached

#### Scenario: Flash Next back to back on GB10
- **WHEN** `generate` runs Flash Next 20 times back to back on spark-5 (15 runs 30 s apart, then 5 runs 180 s apart) with nothing else on the GPU
- **THEN** the kernel log shows no `NV_ERR_NO_MEMORY` from the NVIDIA driver during those runs
