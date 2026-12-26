# Design

## Context

The grouped prefill GEMMs (SHA-759) run every expert's M-tiles in one launch of 256-thread blocks. An SM holds a second
block only when both fit its 102,400 B of shared memory (1,024 B of it reserved per block), 65,536 registers and 1,536
threads. Main's blocks took 84,992 B at BM = 128 and 61,952 B at BM = 64, so one fitted at either height.

## Decisions

### D1. Read the token indices first, then add with `red`

An atomic is a write the compiler must assume may alias the token table, so an index read inside the loop is read again
before each add. Reading them into registers first costs 4 or 8 registers a thread. `red.relaxed.gpu.global.add.noftz.bf16x2`
is the same rounding and ordering as `atomicAdd` on `__nv_bfloat162` and returns nothing. ZenMoE (ZenCompute/ZenMoE,
Apache-2.0) uses the same instruction in its RTX 5090 kernels; no code is taken from it.

### D2. Size the block for two per SM

The limit is `smem_per_sm / 2 - 1,024` = 50,176 B on GB10. A stage is 20,992 B at BM = 128 and 15,360 B at BM = 64, so
the plan gets 2 and 3 stages. Registers are the other limit: 2 blocks x 256 threads x 128 registers is the whole file.
`__launch_bounds__(256, 2)` makes the compiler stay within 128 or spill, so the GPU test checks for local memory.

Alternatives: 16-warp blocks at one per SM keep the idle fill and drain phases in step across the whole SM; three
blocks of 128 threads halve the tensor-core work per epilogue. Neither was timed.

### D3. One f32 per element in the `gate_up` epilogue

A 16-column quantization block spans two warps, and gate and up columns belong to different warps, so the epilogue
needs shared memory. Staging both took BM x 132 f32, 67,584 B at BM = 128, over the two-block limit whatever the stage
count. Now the gate warps write BM x 64 values, a barrier follows, and the up warp that holds the same rows and columns
overwrites each with SiLU(gate) x up. That adds one barrier and gives up nothing in accuracy: the arithmetic is the
same f32 expression, so the intermediate is bitwise the same.

### D4. Keep BM = 128 from 256 rows per expert

Measured with `verify --bench --moe-routes` on spark-5 (GB10, driver 580.178.04, CUDA 13.0.88, 2026-12-25), layer 47's
replayed routes, ms for the quantizer and both GEMMs, median [range]. A run counts only if the vLLM lane served no token
and no other sparkforge ran during it. Runs probes:runs/2026-12-25-SHA-1323-r*, table and patches in
probes:SHA-1323-two-blocks.

| | main | step 1 (D1 only) | BM 64, one block | BM 64, two blocks | BM by the rule, two blocks |
|---|---|---|---|---|---|
| runs | 3 | 3 | 3 | 5 | 3 |
| stages at BM 64 / 128 | 4 / 4 | 4 / 4 | 3 | 3 | 3 / 2 |
| 4,096 tokens (BM 64) | 9.04 [8.91-9.07] | 8.59 [8.56-8.72] | 8.67 [8.61-8.67] | 7.84 [7.70-7.90] | 7.81 [7.78-7.89] |
| 8,192 (BM 64) | 13.49 [13.31-13.52] | 12.24 [12.21-12.58] | 12.41 [12.40-12.59] | 10.83 [10.66-10.95] | 10.94 [10.89-11.05] |
| 16,384 (BM 128) | 21.29 [21.12-21.51] | 18.50 [18.33-18.55] | 20.38 [20.30-20.49] | 17.67 [17.39-17.80] | 17.29 [17.15-17.32] |
| 32,768 (BM 128) | 43.02 [42.97-43.43] | 39.62 [39.53-39.69] | 42.87 [42.69-43.27] | 39.78 [38.89-40.25] | 39.16 [38.49-39.16] |
| 48 layers at 16,384 | 1,050.4 [1,047.7-1,056.4] | 897.1 [895.7-897.2] | 991.4 [991.0-991.7] | 864.3 [860.1-866.2] | 854.9 [850.4-858.8] |

- **BM = 128 stays.** With two blocks on an SM it beats BM = 64 by 9.4 ms over the 48 layers at 16K, and the ranges do
  not overlap. `gate_up` gains (7.98 against 8.57 ms); `down` does not (8.56 against 8.49).
- **The second block gives the gain, not the shorter pipeline.** "One block" runs the BM 64 kernels with 60,000 B asked
  at launch, so only one fits. Going from 4 stages to 3 alone changes 4K by +0.08 ms; adding the second block takes off
  0.83 ms at 4K and 2.71 ms at 16K.

## Risks

- **128 registers is exactly the limit.** A later compiler that needs more spills instead of failing. The GPU test
  asserts 0 B of local memory and two blocks per SM.
- **Two blocks per SM change the order atomics land.** The atomic path's error depends on that order (kernel-codegen
  "The atomic combine's error is bounded by k BF16 half-steps"). Over 5 random
  inputs at two prefill sizes each, main and this change print the same worst error in every `down` row (up to 1.57e-2).
  With the default seed and `--prefill-tokens 8192` they differ, 8.20e-3 on main and 1.23e-2 here
  (probes:SHA-1323-two-blocks/seeds).
- **`verify`'s 1/64 limit on the atomic `down` row fails on some inputs, before and after this change.** One of those 5 inputs (`--seed 6` or 7,
  4,096 tokens) gives 1.57e-2 against 1.5625e-2 on main and on this change alike. kernel-codegen says the atomic path is
  bounded by its half-steps "and not by the stage tolerance"; gpu-verification still holds it to the tolerance. The
  mismatch predates this change, and no tolerance changes here. That this row is inside its half-step bound is an
  inference: `verify` computes that bound for the layer call only. The default seed passes at every size.
