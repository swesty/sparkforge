# Spec Delta

## ADDED Requirements

### Requirement: The MTP layer is checked against the CPU reference

`verify` SHALL check the MTP layer on real weights against the CPU reference at its boundaries: the fused input, the
attention output, the MoE output and the final mixer's streams, measured against each tensor's scale as the decode
step's layer boundaries are. The reference SHALL follow the model's reference implementation, not sparkforge's own
formulas.

#### Scenario: Flash Next MTP layer
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --mtp 4` runs the MTP check from a prefilled prompt (without
  `--mtp` the plan has no MTP kernels to check)
- **THEN** each MTP boundary is within tolerance of the CPU reference and the draft token equals the reference's argmax

### Requirement: The accept kernel is checked exactly at temperature 0

`verify` SHALL run the accept kernel at temperature 0 on crafted rows covering every accepted count from 0 to k,
ties at the argmax, a stop token inside the accepted tokens and a budget that ends inside the round, and compare the
emitted tokens, count and advanced header with a host model of the rule.

#### Scenario: Tie at the argmax
- **WHEN** row 1's two greatest logits are equal at token ids 9 and 4, and draft 2 is 9
- **THEN** draft 2 is rejected and token 4 is emitted, as plain decode would choose

### Requirement: The accept kernel is checked in distribution above temperature 0

`verify` SHALL run the accept kernel at least 10^6 times at temperature above 0 on fixed rows whose softmax has eight
non-negligible tokens, with different RNG offsets, and test the first emitted token and the accepted count against
their exact distributions with a chi-squared test at the 0.001 level.

#### Scenario: A draft the target rarely picks
- **WHEN** draft 1 has target probability 0.05 at row 0
- **THEN** it is accepted in about 5% of runs, and the tokens emitted on rejection follow row 0 without draft 1

### Requirement: The device PLE hash is checked against the host

`verify` SHALL compare the device PLE rows with the host `PleHash` rows for every position of a recorded history that
contains EOS tokens, histories shorter than the n-gram order, and token ids at the vocabulary's ends.

#### Scenario: Short history
- **WHEN** the history holds one token
- **THEN** the device rows equal the host rows with EOS padding for both missing tokens

### Requirement: A verify pass is checked against plain decode

`verify` SHALL run a verify pass on real weights from a prefilled state and compare every row's logits bitwise with
plain steps from the same state, and the state selected after each accepted count with the state plain decode reaches.

#### Scenario: Every accepted count
- **WHEN** the check runs a five-row pass and selects the state for accepted counts 0 through 4
- **THEN** each selected GDN state, conv history and PLE conv history equals bitwise the state after j + 1 plain steps
  for accepted count j (the pending token, then the j kept drafts): one step for j = 0, five for j = 4

### Requirement: Speculative throughput is measured on the fleet prompts

`generate --mtp` SHALL be benchmarked on the fleet A/B prompts (the eight prompts of SHA-884's `bench.py`, two each of
code, math, prose and chat; 384 tokens, the baseline's `max_tokens`; temperature 0, thinking off)
on spark-5 with the GPU otherwise idle, beside the same prompts without `--mtp`, and the run SHALL be saved with the
command, host, CUDA version, commit, tok/s and acceptance.

#### Scenario: The done-when run
- **WHEN** the benchmark runs at k = 4
- **THEN** its record holds tok/s with and without MTP, mean emitted per round and per-position acceptance, beside the fleet engine's 51.6 tok/s

### Requirement: The fused MoE layer with a BF16 shared expert is checked

`verify` SHALL check the F9 layer with a BF16 shared expert against the host reference at M = 1 and, at each verify
width, every row bitwise against the M = 1 layer on the same row, as it checks the MXFP8 form.

#### Scenario: Width 5 against M = 1
- **WHEN** `verify` runs the BF16-shared F9 layer at width 5 on random experts and five rows
- **THEN** each row's output and activations equal the M = 1 layer's on that row bit for bit
