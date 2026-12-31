## MODIFIED Requirements

### Requirement: The grouped kernels read the decode GEMV's packed experts

The grouped kernels SHALL read expert weights and scales from the decode GEMV's per-layer buffers in the packed tile layout, with no second copy. They SHALL convert scale bytes from S0E5M3 to E4M3 assuming every scale is normal; the host launch enforces that. A normal E4M3 scale becomes an S0E5M3 byte from 0x48 to 0xbe, and the host launch SHALL refuse a layer with any other scale byte.

#### Scenario: Same buffers as decode
- **WHEN** a layer's grouped launch is bound
- **THEN** its weight and scale arguments are the `gate_up.weight`, `gate_up.scale`, `down.weight` and `down.scale` buffers the decode GEMV reads

#### Scenario: A scale byte above the normal range
- **WHEN** a layer's `gate_up.scale` or `down.scale` holds the byte 0xbf, which the kernels' subtraction of 0x40 would turn into E4M3's NaN, or 0xff
- **THEN** the layer check refuses the layer, naming it and the count of such bytes
