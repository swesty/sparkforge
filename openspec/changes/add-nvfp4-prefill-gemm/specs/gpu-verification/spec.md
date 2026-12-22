## ADDED Requirements

### Requirement: Grouped prefill checks replay routes from a real prefill

`verify --moe-routes <dir>` SHALL read a layer's routes (token count, k, then per token k expert ids and k routing weights) and build two chunks from it:
- a 4K chunk: the layer's first 4,096 tokens;
- a 16K chunk: all the layer's tokens, then its first tokens again until there are 16,384.

Without the flag, each grouped prefill row SHALL be a skip naming the flag.

#### Scenario: Flash Next routes
- **WHEN** `verify --moe-routes <probes>/SHA-759-moe-prefill-routes/routes` runs for Flash Next
- **THEN** the grouped rows run on a 4,096-token and a 16,384-token chunk, the second built from 14,568 real tokens and 1,816 repeated ones

#### Scenario: No routes
- **WHEN** `verify` runs for Flash Next without `--moe-routes`
- **THEN** each grouped prefill row is reported as skipped with a message naming `--moe-routes`, and no row reports a pass

#### Scenario: Malformed file
- **WHEN** a route file is shorter than its header says, or names an expert id of at least the model's experts
- **THEN** `verify` fails naming the file and the first bad token

### Requirement: Grouped prefill inputs cover the scale range per expert

The grouped checks SHALL use random expert weights whose `down` `input_scale` values span at least 743x across the layer's experts, as in the checkpoint's layer 47, and whose scale bytes cover every normal E4M3 exponent. The activations SHALL be random BF16 rows with some all-zero 16-value blocks.

#### Scenario: Wide down scales
- **WHEN** the grouped inputs are generated
- **THEN** the largest `down` `input_scale` divided by the smallest is at least 743, and each normal E4M3 exponent appears in some weight scale byte

### Requirement: Each grouped prefill stage is checked against its own reference

On each replayed chunk, `verify` SHALL check:
- `quant_fp4_rows` bitwise against the host quantizer;
- the `gate_up` intermediate, dequantized, against the f64 SiLU(gate) x up within the range that rounds to its stored code at its block's scale, plus the scaled tolerance;
- the `down` accumulator against an f64 reference that starts from the kernel's own intermediate bytes, within the scaled tolerance.

Each check SHALL cover sampled tokens across all columns and every row of sampled columns.

#### Scenario: Both chunks on GB10
- **WHEN** `verify --moe-routes` runs for Flash Next on a GB10
- **THEN** every stage passes on the 4K and the 16K chunk

#### Scenario: Mutations are caught
- **WHEN** the `gate_up` epilogue uses expert 0's `down` `input_scale` for every expert, or a ragged M-tile skips its last row, or the routing weight is applied twice
- **THEN** a stage check fails

### Requirement: The gate_up check follows saturation and checks block scales

In a `gate_up` block whose scale saturated at 448, the check SHALL compare a reference value beyond the block's range as that range's bound. On rows checked in every column, each block's scale byte SHALL be within one E4M3 code of the f64 scale, amax / 6 / `input_scale`, rounded to its nearest E4M3 code (ties to even, saturating at 448), so the bound is one representable step at an exponent boundary and in the subnormal range too.

#### Scenario: Saturated block
- **WHEN** a block's f64 values exceed 6 x 448 x `input_scale` and the kernel stores scale 448 with code 6
- **THEN** those values pass

#### Scenario: A block given too large a scale
- **WHEN** a fully checked row's block holds small values with the largest scale byte, so every code rounds to 0 within half a step
- **THEN** the `gate_up` check fails on the block's scale

#### Scenario: A scale two codes below the reference at an exponent boundary
- **WHEN** a block of [12, 0, ...] at `input_scale` 1 (reference scale 2.0) is stored with scale 1.75 and code 6
- **THEN** the check fails, though 1.75 is within 1/8 of 2.0; scale 1.875 passes

#### Scenario: A value rounded up across the narrow side of its code's range
- **WHEN** a block of [6, 3.25, 0, ...] at scale 1 stores 4 for 3.25
- **THEN** the check fails: 4's range starts at 3.5, though 3.25 is within 4's wider half gap of 1

### Requirement: The two combine modes agree, and the ordered one repeats exactly

`verify` SHALL run the atomic and the ordered `down` paths on the same intermediate, each over an accumulator preset to the same nonzero values. Both SHALL be within tolerance of the reference. The ordered path SHALL run again over a NaN-sentinel accumulator preset the same way, and the check SHALL fail unless the two ordered accumulators are bitwise identical.

#### Scenario: Ordered repeat
- **WHEN** the ordered path runs twice on the 16K chunk
- **THEN** the accumulators are bitwise identical, and the atomic path is within tolerance of both

#### Scenario: Combine skips a slot
- **WHEN** `moe_prefill_combine` leaves out each token's last slot
- **THEN** the ordered path's reference check fails

### Requirement: The grouped prefill bench reports per-layer time against its floor

With `--bench` and `--moe-routes`, `verify` SHALL time the quantizer, `gate_up` and the atomic `down` path on each chunk, reading the experts from DRAM. It SHALL report:
- per-layer ms;
- the layer's weight floor: the touched experts' weight and scale bytes over the target's measured DRAM bandwidth;
- TFLOP/s for `gate_up` and for `down` separately, from routed rows (padding not counted), against the 498 TFLOP/s peak.

#### Scenario: Flash Next 16K chunk on GB10
- **WHEN** `verify --bench --moe-routes` runs for Flash Next on spark-5
- **THEN** it prints the 16K chunk's per-layer ms beside its weight floor, and `gate_up` and `down` TFLOP/s on separate rows

#### Scenario: Experts not reread from L2
- **WHEN** a timed stage's touched expert bytes are fewer than 3 x L2
- **THEN** the launches rotate over copies of the expert table, as the grouped GEMV bench does, counted from the stage that reads least (`down`), so no timed launch reads an expert copy the previous 3 x L2 bytes of reads left in L2

#### Scenario: Ten experts
- **WHEN** every token routes to the same ten Flash Next experts (`down` reads 9,216,000 bytes a launch)
- **THEN** the bench rotates over 9 copies, and `gate_up`, `down` and the whole layer each read at least 3 x 24 MiB between two reads of a copy
