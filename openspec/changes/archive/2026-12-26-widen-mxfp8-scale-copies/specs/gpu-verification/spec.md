## MODIFIED Requirements

### Requirement: The MXFP8 GEMM check covers writes, refusals and ordering

The output SHALL be allocated and filled with sentinels to the end of M's last tile, and at least one row past M. An MXFP8 GEMM's row SHALL fail if a row past M is written, if misaligned values of A, or either side's scales half a copy out of alignment, are not refused by their alignment check, or if a copy on another stream completes while the largest GEMM is held at a host gate.

#### Scenario: Rows past M
- **WHEN** the GEMM stores every row of its last tile
- **THEN** its row fails and says that rows past M were written

#### Scenario: Scale alignment not checked
- **WHEN** the host call accepts scales aligned to 4 bytes for a GEMM that copies 16
- **THEN** that GEMM's row fails and says that a misaligned operand was not refused
