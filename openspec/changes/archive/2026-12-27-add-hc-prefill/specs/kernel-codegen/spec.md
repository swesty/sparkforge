# Spec Delta: kernel-codegen

## ADDED Requirements

### Requirement: The mixer prefill kernels compute what decode computes

For 1 to T tokens, the mixer prefill kernels SHALL combine the pending block output into the streams, normalize each stream, project down, activate, project up, gate and average with the BF16 rounding points of the decode kernels. Without a pending block output the state SHALL pass through bit for bit. The final mixer has no injection matrix: it SHALL write no injection values. Nothing past the chunk's last token MAY be written in any output.

#### Scenario: First mixer
- **WHEN** a mixer has no pending block output and its state holds -0
- **THEN** the combined state has the input's bits

#### Scenario: Chunk of 100 tokens
- **WHEN** the chunk ends inside a 128-token tile
- **THEN** rows 100 and up of the state, factors, activated rows, injection and output keep their values

### Requirement: The down partial sums do not depend on block order

The last of a token tile's stream blocks to finish SHALL add the partial sums in stream order, so that repeated runs give the same bits. The arrival counters SHALL return to zero by themselves.

#### Scenario: Two runs
- **WHEN** the same chunk runs twice
- **THEN** the outputs are bitwise equal

### Requirement: 12-bit down weights are rebuilt before the mixer reads them

When the plan stores the down weights in 12 bits, `hc_prefill_unpack` SHALL rebuild one mixer's BF16 down and injection rows bitwise, escapes included. It SHALL be generated only for such a plan.

#### Scenario: Escapes at stream boundaries
- **WHEN** the packed rows hold escapes at every stream's first and last column and one row at the escape limit
- **THEN** the rebuilt weights equal the originals bitwise

#### Scenario: BF16 storage
- **WHEN** the plan keeps the checkpoint's BF16 down weights
- **THEN** no unpack kernel is generated and the down kernel reads those weights directly

### Requirement: Mixer prefill launches go through checked host calls

The host calls SHALL refuse, before any launch and naming the buffer, a chunk outside 1 to T tokens, a buffer too short or misaligned for the chunk, and a written buffer that overlaps another buffer of the call. A mixer SHALL be refused when only one of its injection matrix and its injection output is given.

#### Scenario: Output given as the state
- **WHEN** the combined state is written to the input state's buffer
- **THEN** the call fails stating that the two overlap, and nothing is launched

#### Scenario: Injection output without its matrix
- **WHEN** the final mixer is given an injection output
- **THEN** the call fails stating that both or neither are needed
