# Proposal: MXFP8 prefill GEMMs for Flash Next's dense linears

## Why

Flash Next stores its Gated DeltaNet, sparse-attention and shared-expert projections in MXFP8 (E4M3 values with a
power-of-two scale per 32), and sparkforge has no prefill kernel for them. A 16K prefill therefore has no way to run six
of its linears on GB10's FP8 tensor cores (249 TFLOPS measured). SHA-776 asks for that GEMM, at 60% of the peak or
better on the shapes of gb10-kernel-lab REPORT §13.16.

## What Changes

- **Quantizer `quant_mx8_rows`:** BF16 activation rows to E4M3 with a UE8M0 scale per 32 values, chosen as vLLM does for
  dynamic MXFP8 activations.
- **GEMM `gemm_<linear>`** for every MXFP8 linear with K a multiple of 128 and N a multiple of 8: `mma.sync` with
  hardware block scaling (`kind::mxf8f6f4.block_scale`, m16n8k32), operands copied by TMA, BF16 output.
- **Planning:** a tile, a shared-memory size, blocks per SM and an L2 tile order per linear, listed by `sparkforge plan`.
  A linear the tile cannot cover gets a note.
- **Host calls** that check every operand before launching.
- **Verification:** the quantizer against the host byte for byte, each GEMM against f64, and L2-cold timings.
- **`silu_mul`'s check runs one row.** It launched the manifest's grid, one block row per prefill token on Flash Next,
  over one-row buffers. It wrote out of bounds at every length and faulted at 16,384 tokens, the length this change has
  to verify at.

## Capabilities

### Modified Capabilities

- `kernel-planning`: the MXFP8 prefill plan, and the note for MXFP8 linears it cannot cover.
- `kernel-codegen`: the quantizer, the GEMM and their host calls.
- `gpu-verification`: their checks and timings, and `silu_mul`'s one-row launch.

## Non-goals

- Calling the GEMMs from a Flash Next `prefill_chunk`, which does not exist yet.
- Moving the MoE layer's shared expert from its BF16 copy to these GEMMs. It changes that layer's launch list, buffers
  and numerics, so it is a follow-up.
- MXFP8 routed experts, K outside multiples of 128, and any change to the decode GEMVs.
