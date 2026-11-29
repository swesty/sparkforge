## 1. Planning

- [x] 1.1 `moe_router` only when its staged x plus static shared memory (`moe_router_smem`) fit the target, else a note.
- [x] 1.2 `Bf16Fused`, `MixedFused` and `Composed` only when every kernel of the path fits the target, else no layer and a note naming the kernel.
- [x] 1.3 Host tests: the 4 KiB target across the whole MoE launch sequence, and a width-4,704 layer one byte either side of its shared down GEMV's limit.

## 2. Kernels

- [x] 2.1 Stable-tail SiLU·up in both F9 gate/up epilogues: f32 with an f64 redo for the routed epilogue, the f64 sums kept in the shared epilogue.
- [x] 2.2 f64 shared down rows in the workspace, gated and added in f64 when past 2^100.

## 3. Verification

- [x] 3.1 The routed-only output comes from a down launch with an explicit zero gate.
- [x] 3.2 Tail checks: silu(-96)·2^20 in every slot and 0.5 × 2^128 → BF16 2^127 against f64.
- [x] 3.3 GB10: `verify --bench` passes, F9 timed against main in the same session, a low-energy input passes, and the tail and gate mutations fail.
