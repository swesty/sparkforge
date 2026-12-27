## MODIFIED Requirements

### Requirement: MXFP8 prefill kernels launch through checked host calls

The host calls for the quantizer and the GEMM SHALL refuse, before launching, a stream of another context, an operand shorter than M and the plan need, an operand misaligned for the kernel's copies (for the GEMM's scales, to the plan's `scale_bytes`), an M of 0 or with M x K or its block count past a 32-bit integer, or memory the context cannot use. They SHALL pass their views to the launch, so that event tracking orders other streams behind it.

#### Scenario: Misaligned activations
- **WHEN** A's values start 8 bytes, or its scales 1 byte, past an aligned allocation
- **THEN** the call fails naming that operand's alignment, before launching

#### Scenario: Scales aligned for smaller copies
- **WHEN** either side's scales start 8 bytes past a 16-byte aligned allocation and the plan's `scale_bytes` is 16
- **THEN** the call fails naming that operand's alignment, before launching
