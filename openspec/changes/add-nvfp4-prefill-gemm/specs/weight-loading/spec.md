## ADDED Requirements

### Requirement: The loader counts routed-expert scales that are not normal E4M3

While converting routed-expert scales to S0E5M3, the loader SHALL count, per layer, the `gate_up.scale` and `down.scale` bytes whose E4M3 value is zero or subnormal, and keep the count with the layer's buffers. The count SHALL NOT change what the decode GEMV loads or reads.

#### Scenario: This checkpoint
- **WHEN** Flash Next snapshot `6909a5bed089` is loaded
- **THEN** every layer's count is 0

#### Scenario: One subnormal byte
- **WHEN** the tiny checkpoint has one expert `down` scale byte of 0x03
- **THEN** that layer's count is 1, the load succeeds, and the decode GEMV still reads that block as 3 x 2^-9

### Requirement: The loader records whether each W4A4 expert group has one gate/up activation scale

For each routed-expert group with an `input_scale` buffer, the loader SHALL keep the buffer's F32 values as loaded and report whether every expert's gate and up `input_scale` is one finite, positive value and every `down` `input_scale` is finite and positive. The grouped prefill launch SHALL take that record, and `load` SHALL print each group that fails it with the first mismatch.

#### Scenario: One expert's up scale differs
- **WHEN** a layer's experts all have input scale 0.5 except expert 1's up scale, 0.25
- **THEN** that layer's record fails naming expert 1's up scale and expert 0's gate scale, and every other layer's record is 0.5
