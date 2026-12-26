## ADDED Requirements

### Requirement: MXFP8 prefill GEMMs are checked from quantized activations

For each MXFP8 prefill GEMM, `verify` SHALL quantize random BF16 rows on the GPU and check the GEMM of those rows against an f64 reference, on sampled rows across all columns and every row of sampled columns, with both sides of the first tile's edge among them when the output reaches it. It SHALL run at the planned M, at 37 rows fewer, and at half of it (rounded down) with the manifest's grid, the last two at no fewer than 1 row. Neighbouring blocks SHALL have different scales on both sides.

#### Scenario: Flash Next on GB10
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next on a GB10
- **THEN** the six GEMMs pass

#### Scenario: Mutations are caught
- **WHEN** the GEMM reads the first 32-block's scales for the second, or drops the last K step, or scales both rows of a lane's pair by the first row's scale
- **THEN** every GEMM's row fails

#### Scenario: Short plans
- **WHEN** the planned M is 1, 37 or 38
- **THEN** the shorter runs have 1 and 1 rows, 1 and 18 rows, or 1 and 19 rows

### Requirement: The MXFP8 GEMM check covers writes, refusals and ordering

The output SHALL be allocated and filled with sentinels to the end of M's last tile, and at least one row past M. An MXFP8 GEMM's row SHALL fail if a row past M is written, if misaligned values or scales are not refused by their alignment check, or if a copy on another stream completes while the largest GEMM is held at a host gate.

#### Scenario: Rows past M
- **WHEN** the GEMM stores every row of its last tile
- **THEN** its row fails and says that rows past M were written

### Requirement: The MXFP8 quantizer is checked byte for byte

`verify` SHALL compare `quant_mx8_rows`' codes and scales with the host quantizer's on 64 sampled rows and, whatever K is, on every one of its blocks at the edges of the BF16 and E4M3 ranges, and check that nothing past M is written, in a row of its own for each K.

#### Scenario: Scale one power of two too large
- **WHEN** the quantizer doubles every block's scale
- **THEN** its row fails with the number of differing blocks

### Requirement: MXFP8 prefill kernels are timed one launch at a time from DRAM

With `--bench`, `verify` SHALL time the quantizer and each MXFP8 GEMM at the planned M as the median of 7 launches, each alone on an idle stream after an L2 eviction, and report the GEMM's TFLOP/s. The quantizer's time SHALL NOT be part of the GEMM's.

#### Scenario: Flash Next at 16,384 tokens on GB10
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next on spark-5
- **THEN** every GEMM but `gemm_shared_down` runs at 60% or more of the 249 TFLOP/s peak

### Requirement: A planned MXFP8 GEMM needs its quantizer

`verify` SHALL fail, naming the kernel, when the plan has an MXFP8 prefill GEMM and the manifest lacks that GEMM or a generated `quant_mx8_rows`.

#### Scenario: Quantizer removed
- **WHEN** only `quant_mx8_rows` is removed from Flash Next's manifest
- **THEN** it is named as missing

### Requirement: The silu_mul check launches the rows it has buffers for

`verify` SHALL launch `silu_mul` on one row, whatever number of rows the manifest's grid covers.

#### Scenario: Flash Next at 16,384 prefill tokens
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next, whose `silu_mul` grid has one block row per token
- **THEN** the check reads and writes only its one-row buffers and passes
