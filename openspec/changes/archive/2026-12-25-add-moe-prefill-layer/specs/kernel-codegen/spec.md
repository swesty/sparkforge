# Spec Delta: kernel-codegen

## ADDED Requirements

### Requirement: The prefill router writes f32 logits

The router GEMM at prefill SHALL compute each token's logit for every expert with the BF16 prefill GEMM's `mma.sync` mainloop and f32 accumulation, and store the f32 sums without rounding them to BF16. Every other prefill GEMM SHALL keep its BF16 output.

#### Scenario: Flash Next router at 16K
- **WHEN** the router GEMM runs for 16,384 tokens
- **THEN** it writes 16,384 × 512 f32 logits, and each matches an f64 reference of the same BF16 inputs within the GEMM's f32 accumulation error

#### Scenario: Two logits less than one BF16 step apart
- **WHEN** two experts' exact logits differ by less than one BF16 step at their magnitude, but by more than their two f32 accumulation error bounds together
- **THEN** the stored logits keep their order, as the decode router's f32 logits do

#### Scenario: Two logits within their error bounds
- **WHEN** experts 7 and 300 have exact logits 1 and 1 + 2^-26, which round to the same f32 value
- **THEN** the stored logits may be equal, and the top-k then gives the tie to expert 7

### Requirement: The prefill top-k ranks every token like the decode router

For each token, the prefill top-k SHALL select the k experts with the largest logits using the decode router's key: logit order with every NaN above every number and -0 equal to +0, with an exact tie going to the lower id. It SHALL write the ids in rank order and the weights `exp(l - max)` over the sum of `exp(l' - max)` for the selected experts (renormalized) or for all experts.

#### Scenario: Tie at the cutoff
- **WHEN** a token's 10th and 11th largest logits are equal, for experts 300 and 7
- **THEN** expert 7 takes the 10th slot

#### Scenario: A NaN logit
- **WHEN** one of a token's 512 logits is NaN and the rest are finite
- **THEN** that expert ranks first and every one of the token's weights is NaN, renormalized or not, as the decode router's are

#### Scenario: Every logit zero
- **WHEN** a token's 512 logits are all zero
- **THEN** each of its ten weights is 1/10 when renormalized and 1/512 otherwise

#### Scenario: Every token the same
- **WHEN** all 4,096 tokens of a chunk have identical logits
- **THEN** every token gets the same ten ids and weights as `moe::route` gives for those logits

### Requirement: The device route table equals the host table

From a chunk's top-k ids and weights, the device SHALL build a route table equal bitwise to the one the host builds from the same ids and weights: each sorted row's token and weight, each slot's sorted row, the M-tile entries in expert order and the tile count. An expert's rows SHALL be in token order whatever the launch's timing.

#### Scenario: A layer's replayed routes
- **WHEN** the device builds the table for 16,384 tokens of layer 0's replayed routes
- **THEN** every field equals the host table's, and a second build is bitwise identical

#### Scenario: Ten experts take every token
- **WHEN** all 16,384 tokens route to the same ten experts at BM = 128
- **THEN** the table has 1,280 M-tiles of 128 rows, within the bound of 1,792

### Requirement: A device-built route table comes only from checked ids

A device route table SHALL be built only:
- from the ids and weights the prefill top-k wrote in the same layer call;
- or from host routes that passed the host table's validation.

Its shape (T, k, BM, experts) SHALL come from the plan.

#### Scenario: Replayed route with a bad id
- **WHEN** a replayed route names expert 512 in a 512-expert model
- **THEN** it is refused on the host, naming the token, the slot and the id, before anything is uploaded

#### Scenario: Ids buffer too short
- **WHEN** a table build for 16,384 tokens is given an ids buffer of 163,839 entries
- **THEN** it fails before launching, naming both lengths

### Requirement: The shared expert at prefill runs on its BF16 copy

At prefill the shared expert SHALL run on its exact BF16 copy, with three steps for each token: the gate·up GEMM, SiLU of gate times up rounded to BF16, then the down GEMM. Its output SHALL be gated by `sigmoid(x · w_gate)` and written into the layer accumulator before the routed experts add into it.

#### Scenario: Shared gate closed
- **WHEN** a token's shared gate logit is -200
- **THEN** the token's layer output equals its routed sum alone

#### Scenario: Shared output seeds the accumulator
- **WHEN** a layer call whose router logits are all finite starts on an accumulator holding NaN
- **THEN** no NaN reaches the output, because the gated shared output overwrites the accumulator before any routed add

### Requirement: The MoE prefill layer launches through one checked call

One host call SHALL run a layer's MoE for T tokens in this order:
- router GEMM;
- top-k;
- route table;
- shared expert and its gated write;
- the grouped quantizer, `gate_up` and `down`.

It SHALL fail before the first launch when:
- T exceeds the planned tokens;
- a scratch buffer is shorter than the plan's size for T;
- the engine did not compile this plan's kernels;
- the shared copy or the expert buffers belong to another layer shape.

#### Scenario: Chunk larger than planned
- **WHEN** 16,385 tokens are passed to a layer call planned for 16,384
- **THEN** it fails before any launch, naming both lengths

#### Scenario: Expert buffer smaller than its check was told
- **WHEN** a layer's `down.weight` holds 4 KiB but its check was given the plan's size
- **THEN** the call fails before any launch, naming the layer, the buffer and both sizes

#### Scenario: Logits buffer one element short
- **WHEN** the logits scratch holds 16,384 × 512 - 1 floats
- **THEN** the call fails before any launch, naming the buffer and both sizes
