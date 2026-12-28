# Proposal

## Why

Flash Next's shared expert is stored in MXFP8, but the MoE prefill layer runs it on a BF16 copy made at setup, because
no MXFP8 prefill GEMM existed when the layer was built. One does now, and on spark-5 it is about twice as fast on these
two shapes. The copy costs 471,859,200 bytes and about 33 ms of a 16,384-token prompt.

## What Changes

- The layer's shared expert runs `quant_mx8_rows`, `gemm_shared_gate_up`, `silu_mul`, `quant_mx8_rows` and
  `gemm_shared_down` on the weight bytes decode already holds.
- **BREAKING** (numerics): the inputs of the shared gate, up and down projections are rounded to E4M3 with one
  power-of-two scale per 32 values, as the GDN and QSA projections' inputs already are at prefill. Decode keeps BF16
  inputs. The shared gate's own dot product keeps BF16 x.
- The BF16 copy, `mx8_to_bf16`, the two BF16 shared GEMMs and the copy's scale-range refusal are removed.
- `verify` checks the new stages one by one, and the real-weight check gives decode the same rounded inputs.

## Expected effect on GB10

| per layer at 16,384 tokens | BF16 copy | MXFP8 |
|---|---|---|
| quantize x | none | 0.488 ms |
| gate·up GEMM | 1.505 ms | 0.621 ms |
| quantize the activation | none | 0.099 ms |
| down GEMM | 0.879 ms | 0.478 ms |
| sum | 2.384 ms | 1.686 ms |

The kernel times are measured on spark-5, each alone (probes:runs/2026-12-25-SHA-777-moe-prefill-layer-cycle5,
probes:runs/2026-12-26-SHA-776-mxfp8-gemm-m16384-r1 to -r3). The saving of 0.70 ms a layer, 33 ms over 48 layers, is
arithmetic from different sessions. `verify --bench --moe-routes` will measure the shared stage and the 48-layer sum
before and after in one session (today 3.8 ms a layer and 183 ms).

GPU memory falls by 417,792,000 bytes: the copy, less 54,067,200 bytes of scratch for the quantized rows.

## Non-goals

- The routed experts, the router and decode.
- Fusing the quantizers into `silu_mul` or `quant_fp4_rows`, and speeding up `silu_mul` or the gated write (design.md
  lists what each could save).
- Wiring the chunk runner into `generate`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-codegen`: the shared expert's prefill steps and weights, and what the checked layer call refuses.
- `kernel-planning`: the MoE-layer plan needs the shared expert's MXFP8 GEMM plans, and sizes scratch for its quantized
  rows.
- `gpu-verification`: the bitwise check of the copy goes, the shared stages are checked one by one, and the real-weight
  check stages the shared expert's rounding.
- `weight-loading`: no BF16 copy, and no refusal of scale bytes for its sake.

## Impact

- `src/shared_bf16.rs` (removed), `src/moe_prefill.rs`, `src/plan.rs`, `src/codegen.rs`, `src/engine/chunk.rs`,
  `src/engine/prefill.rs`, `src/moe_prefill_real.rs`, `src/verify/moe_layer_prefill.rs`, `src/gaps.rs`, `src/main.rs`.
- Tests: `moe_layer_prefill.rs`, `moe_layer_prefill_gpu.rs`, `prefill_graph_gpu.rs`, `flash_next.rs`, and the pinned
  source digests.
- `README.md`, `docs/kernels.md`, `docs/performance.md`, the `prefill-gemm` and `moe-grouped-gemv` playbooks, and the
  capstone report.
- The chunk runner's reference (in progress elsewhere) must round the shared expert's inputs too.
