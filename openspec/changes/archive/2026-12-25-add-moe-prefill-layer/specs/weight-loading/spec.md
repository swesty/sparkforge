# Spec Delta: weight-loading

## ADDED Requirements

### Requirement: The shared expert gets an exact BF16 copy for prefill

When a MoE prefill is set up, each layer's MXFP8 shared gate·up (gate rows, then up rows) and down matrices SHALL be copied, on the device, to row-major BF16. Each value SHALL be its E4M3 weight times 2^(scale byte - 127), exactly. The copy SHALL be made only for prefill; decode SHALL keep reading the MXFP8 bytes.

#### Scenario: Flash Next
- **WHEN** the MoE prefill is set up for Flash Next's 48 layers
- **THEN** the copies take 471,859,200 bytes, and each equals a host dequantization of the same bytes, bit for bit

#### Scenario: Decode unchanged
- **WHEN** the decode graph runs after the copies are made
- **THEN** its shared-expert GEMVs read the same MXFP8 buffers as before

### Requirement: A shared-expert scale outside the exact range is refused

Before copying, every UE8M0 scale byte of a shared-expert matrix SHALL lie in 10 to 246. In that range every nonzero E4M3 magnitude (2^-9 to 448) times the scale is a normal finite BF16 value. A byte outside it SHALL fail the MoE prefill setup, naming the layer, the matrix, the byte's position and its value. Decode is not affected.

#### Scenario: Scale byte 9
- **WHEN** a layer's shared down matrix holds scale byte 9
- **THEN** the setup fails naming the layer, `down`, the byte's row and block, and the value 9, and no copy is made

#### Scenario: Scale byte 246
- **WHEN** a block with scale byte 246 holds the E4M3 value 448
- **THEN** its BF16 copy is 448 × 2^119, finite and exact
