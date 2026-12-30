# Spec Delta

## ADDED Requirements

### Requirement: The MTP prefill's GEMMs are generated

For a plan with an MTP layer whose input projections and stacked attention input are BF16, and whose target has mixer and
sparse-attention prefill plans, codegen SHALL generate one hidden x hidden GEMM for both input projections, sized for a
block's streams, and one for the attention input, sized for a block's positions. A plan without an MTP layer SHALL
generate neither, and its source SHALL not change.

#### Scenario: Flash Next with four drafts
- **WHEN** codegen runs for `configs/qwen3.8-flash-next-nvfp4.json` with four drafts planned
- **THEN** it generates `gemm_mtp_fc` for 8,192 rows of 2,560 x 2,560 and `gemm_mtp_qsa_in_proj` for 2,048 rows of 13,952 x 2,560
