## Why

The F9 MoE layer had four edge-case gaps:

- The planner fell back to the composed layer on a target where the composed layer's own kernels don't fit a block's shared memory either: the router and the shared gate/up GEMV each stage 5,120 bytes, and the router adds 4,240 bytes of static keys.
- `verify`'s routed-only output check drove the shared gate to sigmoid 0 by negating x. That relies on x having enough energy, so a correct layer fails on a small input.
- Both F9 gate/up epilogues computed `g / (1 + exp(-g)) * u` in f32. For a very negative gate (-96, with up 2^20) the exponential overflows and the activation becomes -0, where f64 gives about -2.0e-34, which BF16 can represent.
- The down kernel narrowed the shared expert's f64 row sum to f32 before gating it. A row sum of 2^128 became inf, so with gate 0.5 the output was inf instead of 2^127.

## What Changes

- The router is planned only when its staged x plus static shared memory fit the target, and a layer only when every kernel of its chosen path fits. Otherwise the plan carries no router or no layer, plus a note naming the kernel and the bytes.
- `verify`'s routed-only check runs the down launch alone over the layer's activations, with an explicit zero gate in its own `sg` buffer. The normal gate check stays.
- Both F9 epilogues use the stable form of SiLU·up: `e = exp(-|g|)`, then `g/(1+e)·u` for g ≥ 0 and `g·e/(1+e)·u` for g < 0. The routed epilogue stays in f32 and redoes in f64 only a NaN or sub-normal result for a negative gate. The shared epilogue keeps the f64 sums, and uses f32 only while both are below 2^100.
- The shared down rows stay in f64 in the workspace. The combine gates and adds a row of 2^100 or more in f64, and uses f32 otherwise.
- `verify` checks the stated tails against f64 on the real kernels:
  - every slot's activation for gate -96 and up 2^20;
  - the output for a shared row of 2^128 with gate 0.5.

## Impact

- Specs: kernel-planning, kernel-codegen and gpu-verification (each MODIFIED and ADDED).
- Code: `src/plan.rs`, `src/codegen.rs`, `src/verify.rs`, `tests/flash_next.rs`.
- The bundled Flash Next plan is unchanged apart from the down workspace, which grows by `hidden × 4` bytes for the f64 shared rows. F9 timings are unchanged on a GB10.
