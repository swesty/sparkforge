## 1. Implementation

- [x] 1.1 Add `Checkpoint::release` (best-effort `POSIX_FADV_DONTNEED` on Linux, nothing elsewhere) and drop each hashed chunk in `verify_blob`.
- [x] 1.2 Release each checkpoint range in the hybrid copy (`load_plan::fill_buffer`) after it is produced, for tensor parts and for the parts of packed and scale pieces, and every shard when the copy ends (`Checkpoint::release_all`).
- [x] 1.3 Print the checkpoint open and weight copy times in Flash Next `generate`.
- [x] 1.4 Drop what the read-back reads, and prefetch up to 1 GiB ahead of the copy and the read-back (`Ahead`).

## 2. Verification

- [x] 2.1 Linux tests with `mincore` (`tests/page_cache.rs`): an opened blob keeps at most a quarter of its pages cached, and a cold copy in either PLE mode never has more than a quarter of the checkpoint cached and ends with none.

- [x] 2.2 spark-5: `oom-hunt.sh` with the patched build (15 runs 30 s apart, 5 runs 180 s apart) logs no `NV_ERR_NO_MEMORY`; record load time and time to first token against main.

Task 2.1 on spark-5 (ext4), three runs: 1,037 of 5,391 pages at most during the resident copy, 135 during the disk copy, none after either; the blob test passed. With the advice disabled both tests fail (5,379 of 5,391 pages during the copy; 8,191 of 8,191 after the open).

Task 2.2 on spark-5 (driver 580.178.04, CUDA 13.0, checkpoint 6909a5bed089, lane stopped), 2026-12-16; runs in
sparkforge-probes `SHA-1269-checkpoint-page-cache/` (7dd6649). At ef68ae6: 0 of 20 runs logged `NV_ERR_NO_MEMORY`
(main 263d6b6: 12 of 20), free memory never below 38.4 GiB (main: 1.5 GiB), page cache at most 10.9 GiB (main:
108 GiB). Each run took 61.9 s against main's 42.7 s: checkpoint open 12.5 s, copy 30.8 s, read-back 11.7 s. First
token (3,337 ms against 3,368 ms) and decode (29.75 against 29.55 tok/s) did not change. Without the read-ahead
(e01c25f) runs took 71.5 s, also with 0 of 20 errors.
