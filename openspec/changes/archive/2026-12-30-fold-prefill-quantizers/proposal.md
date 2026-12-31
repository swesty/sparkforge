# Proposal

## Why

A Flash Next prompt spends about 107 ms of every 16,384 tokens in kernels that only round BF16 rows to MXFP8 or NVFP4 for
the matrix kernel after them. Each one reads back from memory what the kernel before it just wrote. Prototypes on spark-5
that round inside the kernel before it take 113 ms less in all, with the same output bytes.

## What Changes

- `gdn_prefill`, `hc_prefill_up` and `qsa_prefill_attention` each get a second form that writes its output in MXFP8. The
  prompt chunk runs those forms where an MXFP8 GEMM reads the output, and no longer launches `quant_mx8_rows` at all.
- The MoE layer's quantizer of x writes the routed experts' NVFP4 rows too, so a layer call reads x once and no longer
  launches `quant_fp4_rows`. `quant_mx8_fp4_rows_gate` replaces `quant_mx8_rows_gate`.
- The BF16 forms stay generated, with the same source. They are the reference that `verify` checks the new forms
  against, and the MoE stage's mixer still uses one, because the router reads BF16.
- The chunk plan drops the BF16 copies of the attention mixer's output and of both attention outputs.

Every rounding stays where it is: BF16 first, then MXFP8 or NVFP4.

## Expected effect on GB10

Measured on spark-5 with prototypes made from the generated source, 16,384 tokens, each stage alone after an L2 eviction, 5
processes of 12 rounds, nothing else on the GPU or CPU (probes:SHA-1457-quantizer-folds/summary.txt):

| stage | today | folded | saved a layer | layers | saved a prompt |
|---|---|---|---|---|---|
| `gdn_prefill` and its quantizer | 4,500 µs | 3,203 µs | 1,278 µs | 36 | 46.0 ms |
| the attention's `hc_prefill_up` and its quantizer | 2,741 µs | 2,004 µs | 697 µs | 48 | 33.5 ms |
| `qsa_prefill_attention` and its quantizer | 16,660 µs | 15,129 µs | 1,400 µs | 12 | 16.8 ms |
| the MoE layer's two quantizers of x | 3,220 µs | 2,869 µs | 352 µs | 48 | 16.9 ms |

The saved times are medians of paired differences. The last column is arithmetic: 113 ms in all, if a stage saves as much
inside a prompt as alone. Time to first token for a 16,384-token prompt, before and after in one session, measures that.

## Non-goals

- Changing any rounding, or removing the BF16 one before each quantizer.
- The q/k norm and RoPE fold for `qsa_in_proj`.
- Decode.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-codegen`: the forms that write MXFP8, what they must reproduce, and the MoE layer's merged quantizer.
- `kernel-planning`: when the mixer's MXFP8 form is planned, and the chunk's values.
- `gpu-verification`: byte checks of the new forms, and the bench's stages.

## Impact

- `src/codegen.rs`, `src/plan.rs`, `src/mx8.rs`, `src/input_prefill.rs`, `src/gdn_prefill.rs`, `src/hc_prefill.rs`,
  `src/qsa_prefill.rs`, `src/moe_prefill.rs`, `src/engine/prefill.rs`, `src/engine/chunk.rs`, `src/gaps.rs` and the verify
  modules of the same stages.
- Flash Next's pinned source and plan digests. Other models' plans and sources do not change.
- `README.md`, `docs/kernels.md`, `docs/performance.md`, the `prefill-gemm` playbook, and after the merge the capstone report.
