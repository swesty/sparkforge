## MODIFIED Requirements

### Requirement: The HyperConnection down kernel combines, normalizes and projects

The down kernel SHALL take `W_down, W_inject, state, block_output, injection, norm_weight, state_out, normalized, y`, all 16-byte aligned. Stream s SHALL be combined as bf16(state[s] + 2 sigmoid(injection[s] / streams) x block_output), or left as the state with no block output, then normalized as bf16(c x rrms x (1 + w)) over that stream. Down rows SHALL be f32 dot products with the normalized streams (`W_down`, then `W_inject`), rounded once to BF16, with no state carried between launches.

#### Scenario: Pending combine
- **WHEN** the down kernel runs with a block output, its injection logits and random state
- **THEN** the combined state, the normalized streams and the down rows match the f64 `GatedResidual` reference within 1/64

#### Scenario: First mixer
- **WHEN** the down kernel runs with no block output, while the block buffer it is not given holds NaN
- **THEN** it normalizes the state as given, the combined state it writes equals the state bit for bit (signed zeros included), and the outputs are finite

#### Scenario: Replay
- **WHEN** the down kernel runs on four inputs in turn, then on the first input again over a NaN-sentinel output
- **THEN** the last output is bitwise identical to the first

## REMOVED Requirements

### Requirement: HyperConnection stream partials merge deterministically

**Reason**: The down kernel no longer splits K by stream. One CTA computes each output row over all streams, so there are no stream partials, no arrival counters and no last-CTA merge to order or reset.

**Migration**: Callers drop the `partial` and `count` arguments and their scratch; the decode runtime no longer allocates `hc_partials` or `hc_counters`. The replay determinism this requirement guaranteed is kept by the down kernel's Replay scenario.
