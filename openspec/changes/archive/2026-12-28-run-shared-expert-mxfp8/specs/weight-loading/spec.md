# Spec Delta

## REMOVED Requirements

### Requirement: The shared expert gets an exact BF16 copy for prefill
**Reason**: The MoE prefill layer reads the MXFP8 bytes that decode reads.
**Migration**: None. Prefill binds the loaded buffers, and decode is unchanged.

### Requirement: A shared-expert scale outside the exact range is refused
**Reason**: The range was the one in which the BF16 copy is exact, and there is no copy.
**Migration**: None. The MXFP8 GEMM applies the scale bytes itself, as it does for the GDN and QSA projections.
