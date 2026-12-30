## MODIFIED Requirements

### Requirement: The MTP layer is checked against the CPU reference

`verify` SHALL check the MTP layer on real weights against the CPU reference at its boundaries: the fused input, the
attention output, the MoE output and the final mixer's streams, measured against each tensor's scale as the decode
step's layer boundaries are. The reference SHALL follow the model's reference implementation, not sparkforge's own
formulas. When the plan scores drafts with the 4-bit copy of `lm_head`, the reference for the draft's scores SHALL be
the product with the copy as the host quantizes it from the checkpoint.

#### Scenario: Flash Next MTP layer
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --mtp 4` runs the MTP check from a prefilled prompt (without
  `--mtp` the plan has no MTP kernels to check)
- **THEN** each MTP boundary is within tolerance of the CPU reference and the draft token equals the reference's argmax

#### Scenario: Drafts scored with the copy
- **WHEN** the same check runs with `--draft-head`
- **THEN** the draft's scores are within tolerance of the copy's product, and the draft token equals its argmax or is within a near-tie of it

### Requirement: Speculative throughput is measured on the fleet prompts

`generate --mtp` SHALL be benchmarked on the fleet A/B prompts (the eight prompts of SHA-884's `bench.py`, two each of
code, math, prose and chat; 384 tokens, the baseline's `max_tokens`; temperature 0, thinking off)
on spark-5 with the GPU otherwise idle, beside the same prompts without `--mtp`, and the run SHALL be saved with the
command, host, CUDA version, commit, tok/s and acceptance. A change to how drafts are scored SHALL be measured against
the scoring it replaces in one session, the two alternating.

#### Scenario: The done-when run
- **WHEN** the benchmark runs at k = 4
- **THEN** its record holds tok/s with and without MTP, mean emitted per round and per-position acceptance, beside the fleet engine's 51.6 tok/s

#### Scenario: Two draft heads
- **WHEN** the 4-bit draft head is compared with the full one
- **THEN** the record holds tok/s, tokens per round and per-position acceptance for both, from alternating runs
