## ADDED Requirements

### Requirement: MoE shared-memory needs do not wrap

The MoE layer planner SHALL compute each kernel's shared memory per block in 64 bits, so a need of 2^32 bytes or more is rejected with a note rather than wrapped.

#### Scenario: BF16 fused past u32
- **WHEN** Qwen3-30B-A3B is planned with top-k 32 and expert width 2^26, so `moe_down` stages 2^32 bytes
- **THEN** there is no `moe_layer` and a note says the BF16 fused layer needs 4,294,967,296 B for `moe_down`
