## Why

Flash Next's MoE decode layer runs in seven launches: the router, the grouped NVFP4 routed gate/up, the MXFP8 shared gate/up, `silu_mul`, the routed down, the shared down and `moe_combine`. At 48 MoE layers per token that is about 190 extra launches per token, plus round trips of the gate/up and down outputs through memory. The research plan's fusion F9 runs the layer in three. The composed layer measured 161.5 µs on spark-5, router included.

## What Changes

- `moe_mixed_gate_up`: the routed NVFP4 (gate, up) tile pairs, split over K with a last-split reduce, and the shared MXFP8 row pairs, in one grid, with SiLU·mul in the epilogue; one warp writes the shared gate's sigmoid.
- `moe_mixed_down`: the routed NVFP4 down tiles and the shared MXFP8 down rows in one grid. The last arrival for each 64-row tile writes the weighted sum plus the gated shared row, summed in a fixed order.
- The planner chooses `MixedFused` when hidden and the expert width are whole 64-row tiles and the staged activations fit a block; otherwise the composed layer is kept as the fallback. Splits follow the NVFP4 GEMV's streaming knee.
- The NVFP4 per-tile math and the MXFP8 row dot move into shared helpers (`fp4_tile_fma`, `mx8_dot`), so the GEMVs and the fused kernels use the same numerics.
- `verify` checks the F9 layer. The routed and shared activations are scored separately, and the output is checked twice: as the layer runs it, and with the shared gate at sigmoid 0 (the routed sum alone). Counters must reset, a repeat over sentinels must be bitwise equal, and the timed launches are checked too.

## Impact

- Specs: kernel-codegen (MODIFIED, ADDED), kernel-planning (MODIFIED, ADDED), gpu-verification (MODIFIED, ADDED).
- Code: `src/codegen.rs`, `src/plan.rs`, `src/verify.rs`, `tests/flash_next.rs`.
- The bundled Flash Next plan generates `moe_mixed_gate_up` and `moe_mixed_down` in place of `silu_mul` and `moe_combine`; the standalone expert and shared GEMVs are still generated and checked.
