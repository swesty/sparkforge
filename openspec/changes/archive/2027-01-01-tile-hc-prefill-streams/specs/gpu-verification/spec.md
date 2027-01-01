## ADDED Requirements

### Requirement: Tiled mixers equal the row mixer bit for bit

For a plan with the one pass, `verify` SHALL run the mixer with tiled input, tiled output and both, at every length of the mixer checks, as a first, a combining and a final mixer. It SHALL compare every output with the row mixer's, which the f64 checks cover. Any bit that differs, and any changed value outside the chunk's own tokens, SHALL fail the row. `hc_prefill_repack`, and the step order of `hc_prefill_unpack`, SHALL be compared with the original weights bitwise.

#### Scenario: Flash Next at 16K
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next on a GB10
- **THEN** the tiled rows pass at every length with 0 values different

#### Scenario: A padded row written
- **WHEN** a kernel also writes the tile's rows past a 100-token chunk
- **THEN** its row fails

## MODIFIED Requirements

### Requirement: Mixer prefill kernels are timed alone and as a mixer

With `--bench`, `verify` SHALL time each mixer prefill kernel and the whole mixer at the planned tokens, each on an idle stream after an L2 eviction, and report the median, the spread, the products' TFLOP/s and the time of all the model's per-layer mixers together. With the one pass it SHALL time the kernels and the mixer with tiled streams, and the whole mixer with rows beside them.

#### Scenario: Flash Next at 16,384 tokens
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next
- **THEN** it prints a time for each kernel, for one mixer and for 96 mixers, and one for a mixer in rows
