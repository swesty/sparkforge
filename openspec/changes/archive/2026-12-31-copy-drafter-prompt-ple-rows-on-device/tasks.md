## 1. Engine and check

- [x] 1.1 `block_drafter::prompt` gives its chunk runner the resident table, and `prepare_block_round` drops the chunk's host gather
- [x] 1.2 `verify::block_round` and `compare_runs` ingest chunks the same way; the small-model GPU check passes on spark-5
- [x] 1.3 `openspec validate --all --strict` passes after archiving
