## ADDED Requirements

### Requirement: The QSA indexer is checked against the reference, the selection exactly

For a plan with `qsa_indexer`, `verify` SHALL compare `qsa_index_prep` with the CPU reference (`qsa`) over two groups from position 0 and two ending at the last position. At contexts 1, 5, 2,051, 32,768 and the maximum it SHALL check `qsa_index_select`'s scores against f64 and its selection, exactly, against the reference selection of the GPU's scores, with ties planted at the threshold and a repeat launch. `--bench` times over keys that don't fit in L2.

#### Scenario: Flash Next on GB10
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --bench` runs on spark-5
- **THEN** prep is within one bf16 rounding (keys bitwise) and every selection exact; select takes 4.1, 6.1, 12.9, 33.4 and 121.6 µs at contexts 1, 5, 2,051, 32K and 262K, and prep 6.1 µs

#### Scenario: Mutations are caught
- **WHEN** ties go to the higher id, or the last CTA doesn't reset the counter
- **THEN** `verify` fails; forcing the radix fallback keeps every selection exact
