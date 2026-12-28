# Proposal: prefill kernels for Flash Next's sparse attention (QSA)

## Why

12 of Flash Next's 48 layers use query-selected sparse attention (QSA): an index picks up to 512 groups of 4 earlier
tokens for each token, and attention reads only those. sparkforge can run it for one token at a time only, so
`engine::prefill::ChunkPlan` lists it as missing and a prompt goes through the decode graph token by token.

## What Changes

- **Plan.** A hybrid model with Flash Next's attention and index shapes gets a `qsa_prefill` plan. Any other hybrid model gets
  a note with the reasons.
- **Kernels.** `qsa_prefill_prep` (K/V append, index queries, compressed keys), `qsa_prefill_select` (each token's
  groups) and `qsa_prefill_attention` (gated attention), for 1 to T tokens from any position. They run between the
  MXFP8 GEMMs of the input and output projections.
- **Host call.** `qsa_prefill::QsaPrefill` checks every buffer's size, alignment and overlap before launching.
- **Chunk plan.** The stage's own buffers join the chunk arena, and `QSA` leaves the missing list.
- **Verification.** Each kernel against f64, a split chunk against a whole one, and a chunk against the decode kernels.

## Non-goals

Dense causal prefill attention (SHA-828, built), speculative-decoding widths, the paged cache, and wiring the kernels into
`generate` (SHA-1361).

## Impact

`src/plan.rs`, `src/codegen.rs`, `src/qsa_prefill.rs`, `src/engine/prefill.rs`, `src/verify/qsa_prefill.rs`. Flash Next's
plan.json and generated source change; the other shipped configs' stay byte-identical.
