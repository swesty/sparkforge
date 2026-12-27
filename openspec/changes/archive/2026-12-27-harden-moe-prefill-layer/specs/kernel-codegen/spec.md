## MODIFIED Requirements

### Requirement: A grouped launch takes a layer's buffers only as a checked layer

A launch SHALL take a layer's six expert buffers only as a checked layer, whose one constructor reads the buffers' scales back once and fails, naming the layer, unless: each buffer is exactly one layer's size and aligned; every `gate_up.scale` and `down.scale` byte is a normal E4M3 scale; every gate and up `input_scale` is one finite, positive value and every `down` one finite and positive; every `weight_scale_2` is finite and positive. No separately built record SHALL stand in for these facts.

#### Scenario: Gate and up input scales differ across experts
- **WHEN** expert 0's gate and up input scales are 0.001 and expert 1's are 0.01
- **THEN** the layer check fails naming expert 1 and both values, whatever another layer's check found

#### Scenario: Layer with a subnormal scale
- **WHEN** a layer's routed-expert scales include one subnormal byte
- **THEN** the layer check fails naming the layer and the count, and nothing is launched

### Requirement: A device-built route table comes only from checked ids

A device route table SHALL be built only:
- from the ids and weights the prefill top-k wrote in the same layer call;
- or from host routes that passed the host table's validation.

Its shape (T, k, BM, experts) SHALL come from the plan.

A table poisoned for verification SHALL be unusable until a rebuild succeeds: reading it back or binding it to a launch SHALL fail.

#### Scenario: Replayed route with a bad id
- **WHEN** a replayed route names expert 512 in a 512-expert model
- **THEN** it is refused on the host, naming the token, the slot and the id, before anything is uploaded

#### Scenario: Ids buffer too short
- **WHEN** a table build for 16,384 tokens is given an ids buffer of 163,839 entries
- **THEN** it fails before launching, naming both lengths

#### Scenario: Poisoned table used without a rebuild
- **WHEN** a table is poisoned and then read back or bound to a grouped launch before any rebuild
- **THEN** both fail, and the same table read back after a rebuild equals the host table

### Requirement: The shared expert at prefill runs on its BF16 copy

At prefill the shared expert SHALL run on its exact BF16 copy, with three steps for each token: the gate·up GEMM, SiLU of gate times up rounded to BF16, then the down GEMM. Its output SHALL be gated by `sigmoid(x · w_gate)` and written into the layer accumulator before the routed experts add into it.

#### Scenario: Shared gate closed
- **WHEN** a token's shared gate logit is -200 and its shared output is finite
- **THEN** the token's layer output equals its routed sum alone

#### Scenario: Shared output seeds the accumulator
- **WHEN** a layer call whose shared and routed contributions are all finite starts on an accumulator holding NaN
- **THEN** no NaN reaches the output, because the gated shared output overwrites the accumulator before any routed add

## ADDED Requirements

### Requirement: A device launch takes only a layer read from its own buffers

A device launch SHALL take only a layer whose scales the check read from that layer's own buffers; a layer checked with scale contents its caller supplied SHALL be refused before the first launch.

#### Scenario: Scales read from somewhere else
- **WHEN** a device layer is checked with its buffers' true sizes and addresses but with scale contents the caller supplied
- **THEN** the layer call fails before the router launches, naming the layer
