# Proposal

## Why

In Flash Next's MoE prefill layer the shared expert runs six kernels, and nearly half of its time goes to small steps
that write data to memory for the next kernel to read back. A prototype on spark-5 that does those steps inside the two
matrix kernels takes 47% less time for the stage, with the same output bits.

## What Changes

- The gate·up GEMM also computes SiLU(gate) × up and writes the activation already rounded to MXFP8 (fold A). Today
  `silu_mul` and a second run of `quant_mx8_rows` do that.
- The down GEMM also multiplies each token's row by its shared gate and writes the layer's accumulator (fold B). Today
  `moe_prefill_shared_combine` does that, and reads x a second time for the gate.
- The kernel that rounds x to MXFP8 computes that gate in the same read of x.
- A layer call launches three shared-expert kernels in place of six. Its output keeps every bit.
- The six unfolded steps stay generated as the reference that `verify` checks the folded ones against. A layer call no
  longer launches them, except that `quant_mx8_rows` still serves the GDN and QSA projections.
- The layer's scratch loses three BF16 buffers and gains one gate per token: 146,735,104 bytes less at 16,384 tokens.

## Expected effect on GB10

Measured on spark-5 in the prototype, 16,384 tokens, one session with nothing else on the GPU or CPU, medians of 5
processes of 14 rounds (probes:SHA-1429-shared-expert-folds/summary.txt):

| the shared expert's stage, one layer | time | saved |
|---|---|---|
| today | 3,046 µs | |
| fold A | 2,688 µs | 368 µs |
| fold B | 1,988 µs | 1,058 µs |
| both | 1,624 µs | 1,426 µs |

Over 48 layers both folds save 68.4 ms of a 16,384-token prompt, 89% of the 77 ms the issue allowed for at most. That is
the layer time times 48 (arithmetic). `verify --bench --moe-routes` will measure the 48-layer shared time before and
after in one session; it last read 156.9 ms.

## Non-goals

- Decode, the routed experts, and the GDN and QSA projections, whose kernels' source stays as it is.
- Letting the routed experts' quantizer also write the MXFP8 x.
- A faster GEMM core. The folded GEMMs keep today's tile, loads and math.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-codegen`: which kernels a layer call runs for the shared expert, and what each must reproduce.
- `kernel-planning`: the layer's scratch buffers.
- `gpu-verification`: the shared stage is checked step by step on the unfolded kernels, and the folded call must equal
  them bit for bit.

## Impact

- `src/codegen.rs`, `src/plan.rs`, `src/prefill.rs`, `src/moe_prefill.rs`, `src/moe_prefill_real.rs`,
  `src/verify/moe_layer_prefill.rs`, `src/gaps.rs`, `src/main.rs`.
- Tests: `moe_layer_prefill.rs`, `moe_layer_prefill_gpu.rs`, `flash_next.rs`, `mx8_gemm.rs`, and Flash Next's pinned source
  digests.
- `README.md`, `docs/kernels.md`, `docs/performance.md`, the `prefill-gemm` and `moe-grouped-gemv` playbooks, and after the
  merge the capstone report.
