## ADDED Requirements

### Requirement: The draft head is checked and timed like any dense NVFP4 GEMV

`verify --draft-head` SHALL give `gemv_lm_head_draft` and each of its width variants a row with the checks of the dense
NVFP4 GEMV: checkpoint-format inputs against an f64 reference, the scale and BF16-limit edge cases, and at each width
every row bit for bit equal to the one-row kernel. With `--bench` each SHALL be timed over weights that are not in L2.

#### Scenario: Flash Next on GB10
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --draft-head --verify-rows 2,3,4,5,6,7,8 --bench` runs on a GB10
- **THEN** the eight rows pass below 1/64, and each reports its time and GB/s over 357.6 MB
