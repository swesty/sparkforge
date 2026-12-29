## ADDED Requirements

### Requirement: A BF16 matrix can load as an NVFP4 copy

The loader SHALL be able to quantize a BF16 matrix to NVFP4 while loading, into three buffers beside the matrix's own:
packed codes in the NVFP4 GEMV's tile layout, `(K/16, N)` S0E5M3 scales, and one F32 global scale. Their sizes SHALL
follow from the matrix's shape alone, and admission SHALL count the host memory the quantizer holds.

#### Scenario: Any staging size
- **WHEN** a BF16 matrix is loaded as an NVFP4 copy with any staging size that holds its largest piece
- **THEN** the three buffers hold the same bytes, and the planned bytes equal the bytes allocated

### Requirement: The NVFP4 copy's scales minimize each block's error

The quantizer's global scale g SHALL be 6 x 448 / max |w| over the whole matrix, and the stored one 1 / g. Each run of
16 values along K SHALL have codes E2M1(w x g / scale), at the scale with the least squared error among
E4M3(max |w| of the run x g / 6), the 6 E4M3 values below it and the one above; the first wins a tie. A matrix holding a
NaN or an infinity SHALL fail the load with an error that names the tensor.

#### Scenario: One large value among small ones
- **WHEN** clipping a run's largest value lowers the run's squared error
- **THEN** the run's scale is below E4M3(max |w| x g / 6), and its squared error is no larger than at that scale

#### Scenario: Same bytes as the host quantizer
- **WHEN** a BF16 matrix is loaded as an NVFP4 copy
- **THEN** unpacking the buffers gives the codes and scales `fp4::quantize_weight_block` gives for each run of 16 values

#### Scenario: Not finite
- **WHEN** one value of the matrix is an infinity
- **THEN** the load fails and names the tensor

#### Scenario: All zeros
- **WHEN** every value of the matrix is zero
- **THEN** the copy has zero codes, zero scales and a finite global scale

### Requirement: An NVFP4 copy is read back against the checkpoint

The read-back SHALL unpack the copy's tiles and compare codes, scales and global scale with the checkpoint's matrix
quantized again, under the sampling rule of the other buffers. A mismatch SHALL fail and name the buffer.

#### Scenario: One flipped byte
- **WHEN** one byte of the copy's codes differs on the device
- **THEN** the read-back fails and names the codes buffer

### Requirement: The draft head can be loaded and checked alone

`sparkforge load-weights <dir> --draft-head` SHALL load only the NVFP4 copy of `lm_head`, read back all of it, and run
the generated `gemv_lm_head_draft` on it. Its scores SHALL match an f64 product of the decoded copy within 1/64. The
command SHALL report the largest difference from the BF16 matrix's product as information.

#### Scenario: Flash Next on GB10
- **WHEN** the command runs on the Flash Next checkpoint on spark-5
- **THEN** 357.6 MB are loaded and read back, and the kernel's scores pass
