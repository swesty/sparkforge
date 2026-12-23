## ADDED Requirements

### Requirement: The loader counts routed-expert scales that are not normal E4M3

While converting routed-expert scales to S0E5M3, the loader SHALL count, per layer, the `gate_up.scale` and `down.scale` bytes whose E4M3 value is zero or subnormal, and keep the count with the layer's buffers. The count SHALL NOT change what the decode GEMV loads or reads.

#### Scenario: This checkpoint
- **WHEN** Flash Next snapshot `6909a5bed089` is loaded
- **THEN** every layer's count is 0

#### Scenario: One subnormal byte
- **WHEN** the tiny checkpoint has one expert `down` scale byte of 0x03
- **THEN** that layer's count is 1, the load succeeds, and the decode GEMV still reads that block as 3 x 2^-9
