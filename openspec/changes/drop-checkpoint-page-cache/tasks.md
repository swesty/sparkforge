## 1. Implementation

- [ ] 1.1 Add `Checkpoint::release` (best-effort `POSIX_FADV_DONTNEED` on Linux, nothing elsewhere) and drop each hashed chunk in `verify_blob`.
- [ ] 1.2 Release each checkpoint range in the hybrid copy (`load_plan::fill_buffer`) after it is produced, for tensor parts and for the parts of packed and scale pieces.

## 2. Verification

- [ ] 2.1 Linux tests with `mincore`: an opened blob and a copied hybrid checkpoint leave their pages out of the cache, while disk-mode PLE table pages stay cached.
- [ ] 2.2 spark-5: `oom-hunt.sh` with the patched build (15 runs 30 s apart, 5 runs 180 s apart) logs no `NV_ERR_NO_MEMORY`; record load time and time to first token against main.
