## ADDED Requirements

### Requirement: MXFP8 prefill GEMMs are generated from their plan

For each MXFP8 prefill plan, codegen SHALL generate `gemm_<linear>` with N, K, the tile and `group_n` `constexpr`, and one `quant_mx8_rows` shared by all of them, and list each as `generated`. Without such a plan neither SHALL be listed.

#### Scenario: Flash Next
- **WHEN** Flash Next is generated
- **THEN** the manifest lists six MXFP8 GEMMs and one `quant_mx8_rows` as `generated`

#### Scenario: Llama
- **WHEN** Llama 3.1 8B is generated
- **THEN** its source is unchanged

### Requirement: The MXFP8 GEMM multiplies block-scaled E4M3 on both sides

`gemm_<linear>` SHALL compute C[M][N] = A[M][K] · W[N][K]ᵀ, where A and W are E4M3 values each multiplied by its row's UE8M0 scale for its block of 32, with f32 accumulation and one rounding to BF16. W SHALL be in the checkpoint's row-major layout, the one the decode GEMV reads. The result SHALL NOT depend on where the shared-memory buffer starts, beyond its declared alignment. M is an argument.

#### Scenario: Ragged M and N
- **WHEN** `gemm_gdn_in_proj` (N = 16,480) runs with M 37 rows short of the planned length
- **THEN** every row below M matches the reference in all 16,480 columns, and rows past M are left as they were

#### Scenario: Grid for a longer prompt
- **WHEN** a GEMM is launched with the manifest's grid and half the planned M
- **THEN** the extra blocks exit, and the output matches the reference

### Requirement: Activations are quantized to MXFP8 per block of 32

`quant_mx8_rows` SHALL give each block of 32 BF16 values the smallest power-of-two scale, at least 2^-126, that brings its largest magnitude within 448, and scale 1 to an all-zero block. Each value divided by its scale SHALL round to the nearest E4M3, ties to even. Subnormal BF16 inputs SHALL count as zero of the same sign. Inputs SHALL be finite.

#### Scenario: At the top of the range
- **WHEN** a block's largest magnitude is 448, and another's is 450
- **THEN** the first gets scale 1 and code 0x7E for 448 or 0xFE for -448, and the second scale 2 and code 0x76 for 450 or 0xF6 for -450

#### Scenario: Zero block
- **WHEN** a block holds only zeros
- **THEN** its scale byte is 127 and its codes are signed zeros

### Requirement: MXFP8 prefill kernels launch through checked host calls

The host calls for the quantizer and the GEMM SHALL refuse, before launching, a stream of another context, an operand shorter than M and the plan need, an operand misaligned for the kernel's copies, an M of 0 or with M x K or its block count past a 32-bit integer, or memory the context cannot use. They SHALL pass their views to the launch, so that event tracking orders other streams behind it.

#### Scenario: Misaligned activations
- **WHEN** A's values start 8 bytes, or its scales 1 byte, past an aligned allocation
- **THEN** the call fails naming that operand's alignment, before launching
