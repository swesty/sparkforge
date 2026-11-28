## 1. Kernels

- [x] 1.1 `fp4_tile_fma` and `mx8_dot<R, K>` shared by `GEMV_FP4`, `GEMV_MX8` and the F9 kernels; standalone GEMV timings unchanged on a GB10.
- [x] 1.2 `moe_mixed_gate_up`: routed (gate, up) tile pairs with a split-K last-split reduce and SiLU in the epilogue, shared MXFP8 row pairs, and the shared gate's sigmoid.
- [x] 1.3 `moe_mixed_down`: routed down tiles and shared down rows. The last of each tile's arrivals combines in a fixed order and resets the counter.

## 2. Planning and code generation

- [x] 2.1 `MoePath::MixedFused` with `MoeMixedPlan`; the composed layer stays the fallback (width not whole tiles, or staged activations past the block limit).
- [x] 2.2 Splits from the streaming knee; host tests for Flash Next's geometry, one routed slot, and a width past the knee.
- [x] 2.3 Code generation emits both kernels at `moe_route_topk`; the manifest, note and composed-fallback tests are updated.

## 3. Verification

- [x] 3.1 `verify` checks per-slot-group activations, the output, the routed-only output (shared gate at sigmoid 0), the gate, counters after every launch, a bitwise repeat over sentinels, and the timed launches.
- [x] 3.2 GB10: `verify --bench` passes for Flash Next on several seeds and for the width-672 composed fallback; main's composed layer is timed in the same session; every listed mutation fails.
