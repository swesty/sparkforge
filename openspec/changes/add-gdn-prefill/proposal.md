# Proposal: a prefill kernel for Flash Next's Gated DeltaNet layers

## Why

36 of Flash Next's 48 layers are Gated DeltaNet (GDN) layers, and sparkforge can run them one token at a time only.
`engine::prefill::ChunkPlan` lists GDN as missing, so no prompt chunk can pass layer 0. Repeating the decode kernel is not
an option: it reads and writes a 3.15 MB state per token, at least 24 µs a layer (arithmetic at 262.6 GB/s), about 14 s for
16,384 tokens and 36 layers.

## What Changes

- **Plan.** A model with a GDN decode plan, value heads of 128 and a planned prefill GEMM for `gdn_in_proj` gets a
  `gdn_prefill` plan. Any other GDN model gets a note that says which condition fails.
- **Kernel.** `gdn_prefill` runs one layer over 1 to T tokens: the causal convolution and SiLU, the q and k norms, the
  gates, the gated delta rule and the gated output norm. It takes 16 tokens at a time and keeps the state in registers.
- **Host call.** `gdn_prefill::GdnPrefill` checks every buffer's size, alignment and overlap, launches the kernel and
  leaves the recurrent and convolution state where decode reads them.
- **Chunk plan.** `GDN` leaves the missing list, and the layer's 61,440-byte convolution tail and its projections' buffers join the chunk arena.
- **Verification.** The kernel against f64, a split chunk against a whole one, and both against the decode kernels.

**Expected effect on GB10:** about 3.3 to 3.5 ms a layer at 16,384 tokens, 118 to 126 ms for the 36 layers (measured on the
prototype, probes:SHA-778-gdn-prefill/). vLLM's GDN core takes 308 ms for the same 36 layers (measured, lab:REPORT.md §13.8;
the steps that row includes were not matched). The memory floor is 2.85 ms a layer (arithmetic). `verify --bench` on
spark-5 measures the built kernel.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`: when the GDN prefill plan exists; a chunk no longer counts GDN as missing.
- `kernel-codegen`: what `gdn_prefill` computes, the state it leaves, and the inputs it covers.
- `gpu-verification`: how `gdn_prefill` is checked and timed.

## Non-goals

- Wiring the kernel into `generate` (SHA-1361), the other missing prefill stages (SHA-1360, SHA-757), and any change to the
  input or output projection.
- Speculative-decoding widths and rollback: the call updates the state in place.
- Value heads other than 128, and batches of more than one prompt.
- Closing the rest of the gap to the floor. The prototype reaches 81 to 87% of it; a persistent loop on GB10 tops out near
  234 to 240 GB/s, 3.1 to 3.2 ms.

## Impact

`src/plan.rs`, `src/codegen.rs`, `src/gdn_prefill.rs` (new), `src/engine/prefill.rs`, `src/gaps.rs`, `src/main.rs`,
`src/verify.rs`, `src/verify/gdn_prefill.rs` (new), `docs/kernels.md`, `knowledge/`. Flash Next's plan.json and generated
source change; the other shipped configs' stay byte-identical. The decode kernels do not change.
