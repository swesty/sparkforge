## MODIFIED Requirements

### Requirement: The QSA indexer is checked against the reference, the selection exactly

For a plan with `qsa_indexer`, `verify` SHALL compare `qsa_index_prep` with the CPU reference over up to two groups from position 0 and up to two ending at the last position, one group's keys cancelling. At contexts 1, 5, 2,051, 32,768 and the maximum it SHALL check `qsa_index_select`'s scores against f64 and its selection exactly against the reference selection of the GPU's scores, with a top tie, a cutoff tie only partly selected, the counter 0 after each launch and a repeat over a sentinel.

#### Scenario: Flash Next on GB10
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --bench` runs on spark-5
- **THEN** prep matches (queries and keys error 0, the cancelling group exact) and every selection exact; select takes 4.1, 6.2, 12.7, 35.9 and 122.5 µs at contexts 1, 5, 2,051, 32K and 262K, and prep 6.2 µs

#### Scenario: Mutations are caught
- **WHEN** ties go to the higher id, the last CTA skips the counter reset only at context 1 or only at the last context, or the CPU reference pools in f64
- **THEN** `verify` fails; forcing the radix fallback keeps every selection exact

#### Scenario: Small caches
- **WHEN** Flash Next with 4, 8 or 12 maximum positions (1, 2 or 3 groups) is verified, with and without `--bench`
- **THEN** every prep window and the timed launch stay inside the cache, and every indexer row passes
