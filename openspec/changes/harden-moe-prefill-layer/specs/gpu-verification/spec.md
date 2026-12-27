## MODIFIED Requirements

### Requirement: The prefill router and top-k are checked against f64

`verify` SHALL check the prefill router on random BF16 inputs and router weights for a 4,096-token chunk:
- each f32 logit against an f64 reference, within a bound on f32 accumulation error;
- every token's ids and weights against `moe::route` on the device's own logits;
- the ids against a routing of the f64 logits, where a mismatch is a cutoff tie only if f32 logits within each expert's own bound make the selection possible, an exact tie going to the lower id as the device's top-k gives it.

#### Scenario: Flash Next router
- **WHEN** `verify` runs for Flash Next on a GB10
- **THEN** the router row passes with every token's ids equal to `moe::route` on the device logits, and the count of tokens with a cutoff tie is reported

#### Scenario: Top-k swaps two experts
- **WHEN** the top-k writes a token's 9th and 10th ids in the wrong order
- **THEN** the top-k row fails, naming the token

#### Scenario: Interval ends that touch
- **WHEN** a token's f64 logits are 0 and 0 with zero bounds, and the device selects expert 1 of experts 0 and 1
- **THEN** the selection fails as unreachable, because expert 0 wins that exact tie; with the ids the other way round it passes, and the same holds for logits -0 and +0

#### Scenario: Interval ends between two f32 values
- **WHEN** a token's f64 logits are 1 and 1 + 2^-23 with bounds of 2^-24, and the device selects expert 0 of experts 0 and 1
- **THEN** the selection fails as unreachable, because expert 0's f32 logit is at most 1 and expert 1's at least 1 + 2^-23

#### Scenario: An interval end that rounds onto an f32 value
- **WHEN** a token's f64 logits are 0.75 and 1 with bounds of 0.25 - 2^-55 and 0, and the device selects expert 0
- **THEN** the selection fails as unreachable, though 0.75 + (0.25 - 2^-55) rounds to 1 in f64; with a bound of exactly 0.25 it passes

### Requirement: The MoE prefill bench covers every replayed layer

With `--bench --moe-routes`, `verify` SHALL time each stage at 16,384 tokens: router GEMM, top-k, route table, shared expert, quantizer, `gate_up` and `down`. Weights are read from DRAM. It SHALL print:
- the routed stages per present layer;
- the sums over the present layers for routed experts, router and top-k, route table, shared expert, and the total;
- vLLM's routed-only bars beside the routed sum.

#### Scenario: All 48 layers
- **WHEN** all 48 route files are present
- **THEN** the bench prints 48 per-layer rows and "MoE ms per 16K prefill" for routed, router, routing, shared and total, with the routed sum beside 1,766 ms (vLLM real text, 36.8 ms × 48) and 1,366 ms (vLLM random tokens)

#### Scenario: One route file
- **WHEN** only `l47.bin` is present
- **THEN** the bench times layer 47 alone and says that the sums cover 1 of 48 layers

### Requirement: Real-weight MoE prefill matches decode

`load-weights --check-moe-prefill` SHALL load the checkpoint, then run one MoE prefill layer call for layers 0 and 47 on 64 random tokens of unit RMS. Each token SHALL be compared, stage by stage, with the decode MoE kernels run on that token alone. Where the ids agree, both stages SHALL pass. Differing ids SHALL count only as a reported cutoff tie within the logit bound.

#### Scenario: Flash Next checkpoint
- **WHEN** the check runs on spark-5 with the reference checkpoint loaded
- **THEN** both layers pass, and it prints the largest difference and the number of tokens with a cutoff tie

#### Scenario: The comparison is staged on the prefill's rounding
- **WHEN** a token is compared
- **THEN** decode's `gate_up` takes x rounded to NVFP4 at the layer's gate/up `input_scale` (the shared slot and gate take x), and each routed slot's stored intermediate row is within 3 steps of decode's activation, a step being the row block's E4M3 scale times the expert's `down` `input_scale`, and each block's scale is one the prefill's quantizer could pick near decode's block and could pair with the block's largest code, so a block of scale byte 0 holds only zero codes
- **AND** decode's `down` takes those stored rows, dequantized, and each token's largest difference between the prefill's ordered-mode output and decode's, over the largest magnitude of decode's output for that token, is held below 1/64 (zero or NaN as above)
- **AND** the prefill's atomic-mode output is held to the atomic bound against its ordered output
- **AND** the difference from plain W4A16 decode (about 0.1 on Flash Next) and the count of intermediate values rounded differently are printed for information

## ADDED Requirements

### Requirement: The MoE prefill bench times the routes the table check read

The bench SHALL time the routes the table check read, from that one read, and SHALL NOT read the route files again. Only a route file that does not exist SHALL count as an absent layer; a path that is not a regular file, or any other failure to look one up, SHALL fail the check, naming the file. A bench that times no layer SHALL fail rather than print sums.

#### Scenario: Route files replaced after the table check
- **WHEN** a route file is replaced with other valid routes after the replayed tables are checked
- **THEN** the bench times the routes the table check read, not the replacement

#### Scenario: Route file lookup fails
- **WHEN** looking up one layer's route file fails with an error other than not found, while another layer's file is readable
- **THEN** the check fails naming that file, instead of running on the readable layer alone

#### Scenario: Route path that is not a regular file
- **WHEN** one layer's route path is a named pipe or a directory, while another layer's file is readable
- **THEN** the check fails naming that path
