## MODIFIED Requirements

### Requirement: The QSA indexer is checked against the reference, the selection exactly

For a plan with `qsa_indexer`, `verify` SHALL compare `qsa_index_prep` with the CPU reference over up to two groups at each end of the cache, one cancelling. At contexts 1, 5, 2,051, 32,768 and the maximum it SHALL check `qsa_index_select`'s scores against f64 and its selection exactly against the reference selection of its scores, with a top tie and a partly selected cutoff tie placed by the GPU's scores, the counter 0 after each launch and after timing, and output over a sentinel.

#### Scenario: Flash Next on GB10
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --bench` runs on spark-5
- **THEN** prep matches (queries and keys error 0, the cancelling group exact) and every selection exact; select takes 4.1, 6.2, 12.8, 35.7 and 122.0 µs at contexts 1, 5, 2,051, 32K and 262K (up to 161 µs at 262K on other data, when the threshold search needs a second pass), and prep 6.1 µs

#### Scenario: Mutations are caught
- **WHEN** ties go to the higher id, the last CTA skips the counter reset only at context 1, only at the last context, or on a single timed launch, or the CPU reference pools in f64
- **THEN** `verify` fails; forcing the radix fallback keeps every selection exact

#### Scenario: Small caches
- **WHEN** Flash Next with 4, 8 or 12 maximum positions (1, 2 or 3 groups) is verified, with and without `--bench`
- **THEN** every prep window and the timed launch stay inside the cache, and every indexer row passes
