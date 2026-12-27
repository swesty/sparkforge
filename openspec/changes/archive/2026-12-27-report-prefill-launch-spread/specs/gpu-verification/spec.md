## MODIFIED Requirements

### Requirement: MXFP8 prefill kernels are timed one launch at a time from DRAM

With `--bench`, `verify` SHALL time the quantizer and each MXFP8 GEMM at the planned M over 41 launches, each alone on an idle stream after an L2 eviction. It SHALL report their median as the kernel's time, print their 10th and 90th percentiles in the row, and report the GEMM's TFLOP/s from the median. The quantizer's time SHALL NOT be part of the GEMM's.

#### Scenario: Flash Next at 16,384 tokens on GB10
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next on spark-5
- **THEN** every GEMM but `gemm_shared_down` runs at 60% or more of the 249 TFLOP/s peak

#### Scenario: Some launches are slow
- **WHEN** a quarter of a kernel's launches take twice as long as the rest
- **THEN** the reported time is that of the rest, and the row's 90th percentile is the slow time
