# Proposal: prefill kernels for Flash Next's HyperConnection mixers

## Why

Every layer of Flash Next runs two HyperConnection mixers, 96 in all, plus one final mixer before the head. sparkforge
can run a mixer for one token at a time only, so `engine::prefill::ChunkPlan` lists it as missing. Running the decode
kernels per token is not an option: one mixer takes about 60 µs a token (measured, `verify --bench`), about 94 s for 96
mixers over 16,384 tokens (arithmetic).

## What Changes

- **Plan.** A hybrid model with 4 streams gets an `hc_prefill` plan: the tiles of the two
  products and whether decode stores the down weights in 12 bits. Any other hybrid model gets a note with the reasons.
- **Kernels.** `hc_prefill_combine`, `hc_prefill_down` and `hc_prefill_up`, for 1 to T tokens, with decode's BF16
  rounding points. With 12-bit down weights, `hc_prefill_unpack` rebuilds one mixer's BF16 weights first.
- **Host call.** `hc_prefill::HcPrefill` checks every buffer's size, alignment and overlap before launching.
- **Chunk plan.** The mixer's scratch joins the chunk arena, and `HyperConnection mixer` leaves the missing list.
- **Verification.** Each kernel against f64, a split chunk against a whole one, and both against the decode kernels.

## Non-goals

MXFP8 mixer weights (SHA-976), decode and speculative-decoding widths, and wiring the kernels into `generate` (SHA-1361).

## Impact

`src/plan.rs`, `src/codegen.rs`, `src/hc_prefill.rs`, `src/engine/prefill.rs`, `src/verify/hc_prefill.rs`. Flash Next's
plan.json and generated source change; the other shipped configs' stay byte-identical.
