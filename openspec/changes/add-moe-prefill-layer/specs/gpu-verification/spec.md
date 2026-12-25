# Spec Delta: gpu-verification

## ADDED Requirements

### Requirement: The prefill router and top-k are checked against f64

`verify` SHALL check the prefill router on random BF16 inputs and router weights for a 4,096-token chunk:
- each f32 logit against an f64 reference, within a bound on f32 accumulation error;
- every token's ids and weights against `moe::route` on the device's own logits;
- the ids against a routing of the f64 logits, where a mismatch counts only for experts tied with the cutoff within the logit bound.

#### Scenario: Flash Next router
- **WHEN** `verify` runs for Flash Next on a GB10
- **THEN** the router row passes with every token's ids equal to `moe::route` on the device logits, and the count of tokens with a cutoff tie is reported

#### Scenario: Top-k swaps two experts
- **WHEN** the top-k writes a token's 9th and 10th ids in the wrong order
- **THEN** the top-k row fails, naming the token

### Requirement: The device route table is checked bitwise against the host table

`verify --moe-routes` SHALL build the device route table for each present layer's replayed routes at 4,096 and 16,384 tokens, and for the router's own ids. It SHALL compare every field bitwise with the host table built from the same ids and weights. A mismatch fails the row, naming the layer, the field and the first differing index.

#### Scenario: Flash Next's 48 route files
- **WHEN** `verify --moe-routes <probes>/SHA-759-moe-prefill-routes/routes` runs for Flash Next
- **THEN** 96 replayed-route tables and the router-produced table equal the host tables

### Requirement: The BF16 shared copy is checked bitwise

`verify` SHALL copy synthetic MXFP8 matrices that hold every finite E4M3 code under scale bytes 10, 127 and 246, and compare the copy bitwise with a host dequantization. It SHALL also check that scale bytes 9 and 247 are refused.

#### Scenario: Every code at the range edges
- **WHEN** the copy kernel runs on the synthetic matrices
- **THEN** every BF16 value equals the host's, and bytes 9 and 247 each fail the setup with the byte named

### Requirement: The MoE prefill layer is checked against a staged f64 reference

`verify --moe-routes` SHALL run a whole layer call in ordered mode on a 4,096-token chunk and compare its output with an f64 reference. That reference takes the device's ids and routing weights, the BF16 shared copy and the routed experts, and SHALL agree below 1/64. The atomic mode SHALL agree with the ordered one within k + 1 BF16 half-steps per token.

#### Scenario: Flash Next layer
- **WHEN** the layer check runs on random experts, a random shared expert and router, and 4,096 tokens
- **THEN** the ordered output is below 1/64 of the reference, a repeat is bitwise identical, and the atomic output is within its bound of the ordered one

#### Scenario: Atomic adds round at the running sum
- **WHEN** a token's routed rows partly cancel its shared output
- **THEN** each half-step of the atomic bound is taken at the largest magnitude a partial sum of that token can reach (the shared seed's absolute value plus its routed rows'), not at the final output's

#### Scenario: Shared expert left out
- **WHEN** the layer call skips the shared expert's write
- **THEN** the layer row fails, naming the first token whose shared part is missing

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
- **THEN** decode's `gate_up` takes x rounded to NVFP4 at the layer's gate/up `input_scale` (the shared slot and gate take x), and each routed slot's stored intermediate row is within 3 steps of decode's activation, a step being the row block's E4M3 scale times the expert's `down` `input_scale`
- **AND** decode's `down` takes those stored rows, dequantized, and the prefill's ordered-mode output is held below 1/64 of the token's largest value
- **AND** the prefill's atomic-mode output is held to the atomic bound against its ordered output
- **AND** the difference from plain W4A16 decode (about 0.1 on Flash Next) and the count of intermediate values rounded differently are printed for information
