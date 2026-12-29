# Design

## Context

See proposal.md for the motivation. The prototype and its results are in sparkforge-probes
`SHA-1429-shared-expert-folds/`. All times are measured on spark-5 (GB10, driver 580.178.04) on 2026-12-28 at 16,384
tokens, each kernel alone after an L2 eviction:

| today | µs | folded | µs |
|---|---|---|---|
| `quant_mx8_rows` on x | 482 | `quant_mx8_rows_gate` | 525 |
| `gemm_shared_gate_up` | 610 | `gemm_shared_act` | 612 |
| `silu_mul` | 225 | | |
| `quant_mx8_rows` on the activation | 94 | | |
| `gemm_shared_down` | 466 | `gemm_shared_down_gated` | 478 |
| `moe_prefill_shared_combine` | 1,072 | | |

The folded GEMMs keep 128 registers a thread, their shared memory (40,976 and 34,832 bytes) and two blocks per SM.

## Goals / Non-Goals

**Goals:** the prototype's kernels in the checked layer call, with every rounding point and output bit kept.

**Non-Goals:** removing the BF16 roundings. That could improve accuracy, but the output would no longer be comparable bit
for bit.

## Decisions

**D1. The folds are epilogues of the one GEMM template.** `GEMM_MX8` gets an epilogue parameter: plain, activation or
gated. The K loop, tile and loads are shared. The source generated for the six plain GEMMs must stay byte-identical, which
a test checks. A second copy of the template was the alternative; it would let the two drift apart.

**D2. Fold A pairs 64 gate columns with the same 64 up columns.** A block loads two 64-row boxes of the packed weight in
place of one of 128, so its shared memory does not change. The template already passes its BF16 tile through shared memory,
and the epilogue reads gate and up from that tile. A block of 32 activation values shares one MXFP8 scale and lies in
four lanes of one warp. The plan requires a shared width that is a multiple of 64; Flash Next's is 640. Any other width
gets no MoE-layer prefill plan, with a note.

**D3. The gate is computed where x is quantized, one token per warp.** Each lane then adds the same products in the same
order as `moe_prefill_shared_combine`, so the gate has the same bits. Adding the sum to `quant_mx8_rows` was the
alternative, but its blocks of 2,048 values split a row of 2,560, which would change the order. This quantizer is 43 µs
slower than the plain one, and saves the second read of x. Issuing its loads ahead gained nothing (526 against 525 µs), so
the plain loop is kept.

**D4. The unfolded kernels stay, as the reference.** `verify` runs the six steps on their own buffers with today's f64
checks, then requires the folded call's quantized x, quantized activation and gated output to equal theirs byte for byte.
Checking the folds against f64 directly was the alternative. The activation comes out only as E4M3, so that check would
have to allow a whole E4M3 step wherever a value sits near a rounding threshold. The cost is three kernels in the generated
module that a layer call does not launch: `gemm_shared_gate_up` and `gemm_shared_down`, which keep their own rows and
TFLOP/s, and `moe_prefill_shared_combine`. `silu_mul` stays for the same reason and for the composed decode layer.

**D5. The step buffers belong to the checks.** `MoePrefillScratch` drops the BF16 gate·up, activation and output and gains
an f32 gate per token. The unfolded run allocates its own, for the check's tokens only.

**D6. `SharedKernels` holds the three folded kernels with the two GEMM plans.** It is still built once and checked against
the plan, source and engine. The layer call still compares its plans with its own, and all its checks still run before the
first launch.

**D7. Before and after come from one session.** Two spark-5 directories, `main` at the branch point and this change, run
alternately, three runs each, through `save-run.sh`. Only runs with `gpu_shared: no` and `cpu_shared: no` count.

**D8. The engine remembers the MoE-layer plan its source passed.** The top-k and the route table first check that the
engine's source holds the plan's kernels, by generating that source again. With the folded kernels in it, one check takes
223 µs of a spark-5 CPU, longer than either launch takes the GPU, so their bench rows showed the CPU's time: 155 µs on `main`
became 270 µs for a top-k whose machine code had not changed. The source never changes after loading, so a plan that passed is
now compared field by field, and any other plan is still checked in full. Leaving the folded kernels out of the check was the
alternative; it would let a launch take kernels generated for another plan.

## What this leaves on the table

At 1,624 µs the stage is at 2.5 times its GEMMs' compute floor of 0.65 ms (arithmetic at the measured 249 TFLOPS peak).

- `quant_mx8_rows_gate` reads and writes 127 MB at 242 GB/s. At the measured 262.6 GB/s peak it would save at most 1.9 ms
  over 48 layers (arithmetic).
- `quant_fp4_rows` also reads x. If it wrote the MXFP8 x and the gate too, a layer would read x once less, at most 15 ms over
  48 layers (arithmetic). The issue excludes it.

## Risks / Trade-offs

- [A fold and the unfolded steps are wrong in the same way] → The unfolded steps keep their f64 checks, and the whole
  layer is still compared with f64.
- [The prototype was compiled with nvcc and sparkforge compiles with NVRTC, so SiLU or the gate could differ in a bit] →
  `verify` makes the comparison on the NVRTC build, at 4,096 tokens and on two plan sizes. A GPU test covers ragged
  token counts.
- [The gain in the layer differs from the prototype's] → D7 measures it. If the stage is not faster, stop and report before
  opening the PR.
- [Other open branches edit `src/plan.rs` and the pinned digests] → Whichever lands second merges `main` and regenerates the
  digests.

## Migration Plan

One PR. The layer call's signature does not change for the chunk runner. Reverting the PR restores the six launches.
