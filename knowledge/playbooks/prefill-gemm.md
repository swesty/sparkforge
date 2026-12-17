<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->


# Playbook: prefill GEMMs (NVFP4 W4A4 and MXFP8, M of 1,024 and up)

Last checked: 2026-12-16 (sparkforge `4905a0a`; FlashInfer 0.7.7 measured on spark-5 in SHA-1261, added in SHA-1267; no
published-work search yet, see "Published, not yet tried on GB10"). Labels and source names are defined in
[../README.md](../README.md); hardware numbers are in [../gb10.md](../gb10.md).

**Scope:** the dense projections of Flash Next at prompt-chunk sizes: `y = x Wᵀ` with M tokens, FP4 (NVFP4, block 16) or
FP8 (MXFP8, block 32) weights and activations. SHA-759 is the NVFP4 W4A4 GEMM, SHA-776 the MXFP8 GEMM. Neither is built.
Decode GEMVs (M = 1) are in [gemv-m1.md](gemv-m1.md), MTP verify rows in [gemv-m2-5.md](gemv-m2-5.md), grouped MoE
prefill (SHA-777) in [moe-grouped-gemv.md](moe-grouped-gemv.md).

## The limit

Whether a prefill GEMM is limited by the tensor cores or by DRAM depends on the shape, and the smaller shapes are
memory-limited on paper even at M = 4,096. Unverified arithmetic from [../gb10.md](../gb10.md#compute-peaks), counting
every byte a GEMM moves: weights with their block scales (0.5625 byte per weight in NVFP4, 1.03125 in MXFP8), the
quantised activation (M × K at the same rate) and the BF16 output (2 bytes × M × N). Two floors per cell:

- **t_compute = 2 M N K / peak**, with the measured `mma.sync` peaks of 498 TFLOPS (NVFP4 `m16n8k64`,
  `kind::mxf4nvf4`) and 249 TFLOPS (FP8 `m16n8k32`).
- **t_dram = all bytes / 262.6 GB/s**, the ideal time to move the assumed bytes at the streaming peak, with every output
  byte assumed to reach DRAM and no activation reuse. It is a minimum for that traffic, not a prediction: the same bytes
  at a lower sustained bandwidth take longer (the 23.37 MB of NVFP4 `down` at M = 4,096 take 116.8 µs at 200 GB/s), and
  if part of the output stays in L2 the real traffic is smaller and the real floor lower.

A cell is compute-limited when its FLOP per byte is above the ridge point against 262.6 GB/s: 1,896 in NVFP4 and 948 in
MXFP8.

| shape | M | NVFP4: FLOP/B, t_compute, t_dram (µs) | MXFP8: FLOP/B, t_compute, t_dram (µs) |
|---|---|---|---|
| `qkvz` | 1,024 | 1,465, 172.5, 223.2 | 1,080, 345.0, 302.8 |
| | 4,096 | 2,099, 690.0, 623.4 | 1,825, 1,379.9, 717.0 |
| `out` | 1,024 | 1,827, 64.7, 67.1 | 1,152, 129.4, 106.4 |
| | 4,096 | 2,930, 258.7, 167.5 | 2,041, 517.5, 240.5 |
| `gu` | 1,024 | 1,130, 13.5, 22.6 | 771, 27.0, 33.1 |
| | 4,096 | 1,473, 53.9, 69.4 | 1,088, 107.8, 94.0 |
| `down` | 1,024 | 514, 6.7, 24.9 | 441, 13.5, 29.0 |
| | 4,096 | 574, 27.0, 89.0 | 529, 53.9, 96.6 |

What the table says (unverified arithmetic; the first bullet's check is measured):

- **Only some cells are compute-limited.** In NVFP4, `out` at M = 4,096 is clearly above the ridge and `qkvz` at
  M = 4,096 is just above it (the two floors, 690 and 623 µs, are close); `qkvz` and `out` at M = 1,024, `gu` and `down`
  are below it. In MXFP8, `qkvz` and `out` at both M and `gu` at 4,096 are above the ridge; `gu` at 1,024 and `down` are
  not. The earlier version of this page counted only weight bytes and called every cell compute-limited from about
  M = 500; with the activation and output counted that does not follow.
- **The largest byte count depends on the cell** (arithmetic from the byte formulas above). The BF16 output is largest
  in NVFP4 on every cell except `out` at M = 1,024, and in MXFP8 on `qkvz` at M = 4,096 and on `down`. The weights are
  largest in NVFP4 `out` at 1,024 and in MXFP8 `qkvz`, `out` and `gu` at 1,024. The activation is largest in MXFP8
  `out` and `gu` at 4,096. For example NVFP4 `qkvz` at 4,096 writes 134 MB against 23.6 MB of weights, and MXFP8 `out`
  at 4,096 reads 26.0 MB of activation against 16.2 MB of weights and 21.0 MB of output.
- **The assumed traffic is an overestimate for at least one cell.** FlashInfer's cuDNN NVFP4 `down` at M = 4,096 takes
  82.9 µs, below the 89.0 µs that the assumed 23,367,680 bytes need at the streaming peak. The harness counted those
  bytes, so 23,367,680 bytes in 82.9 µs is 281.9 GB/s, above the 262.6 GB/s peak (measured: `results/fi-077/results.jsonl`).
  Fewer than the assumed bytes therefore reached DRAM inside the timed region. That the rest stayed in the 24 MiB L2 is an
  inference; no DRAM counter was read. How much of each shape's output stays in L2 is the open question under `down`
  below, and the compute-limited classification above holds only under the full-traffic assumption: L2 retention raises
  the FLOP per byte of a cell.

The project target is 60% of each peak (`docs/kernels.md`, "Prefill kernels" table). For NVFP4 `down` at M = 4,096 that
is 44.9 µs. Moving 44.9 µs of traffic at the 262.6 GB/s peak is 11.8 MB, so the target needs fewer than 11.8 MB of the
23.4 MB to reach DRAM, which means at least 11.6 MB of the 21.0 MB output must stay in L2 (arithmetic, unverified).

## Current best on GB10

sparkforge has no NVFP4 or MXFP8 prefill GEMM. Its BF16 GEMM reaches 65.6–75.1 TFLOPS at M = 2,048 against cuBLAS's
81.3–100.8 (measured: PR #27, SHA-751, `docs/kernels.md`). The only NVFP4 and MXFP8 numbers on this GB10 are FlashInfer's.

### External bars: FlashInfer 0.7.7 on this GB10

Measured on spark-5 (GB10, cc 12.1, 48 SMs; FlashInfer 0.7.7, torch 2.13.0+cu130, cutlass-dsl 4.9.0, cuDNN 92000), cold L2
with the read flush, median of `bench_gpu_time` (CUPTI), the fastest backend per cell. TFLOPS is 2 M N K over the time;
the percentage is of the measured peak for the format (498 NVFP4, 249 MXFP8). GB/s is not shown: at these M it counts
L2 reuse and exceeds the DRAM peak on some cells. Source: probes:SHA-1261-flashinfer-3170/results/summary-cold.md and
`results/fi-077/results.jsonl` (measured).

| FlashInfer shape (N × K) | M | best NVFP4 W4A4 | best MXFP8 |
|---|---|---|---|
| `qkvz` 16,384 × 2,560 | 1,024 | cute-dsl, 291.1 µs, 295 TFLOPS (59%) | cuDNN, 499.5 µs, 172 TFLOPS (69%) |
| | 4,096 | b12x, 1,089.2 µs, 315 TFLOPS (63%) | b12x, 2,175.1 µs, 158 TFLOPS (63%) |
| `out` 2,560 × 6,144 | 1,024 | cuDNN, 104.8 µs, 307 TFLOPS (62%) | cuDNN, 187.0 µs, 172 TFLOPS (69%) |
| | 4,096 | cuDNN, 367.5 µs, 351 TFLOPS (70%) | cuDNN, 732.1 µs, 176 TFLOPS (71%) |
| `gu` 1,280 × 2,560 | 1,024 | b12x, 26.0 µs, 258 TFLOPS (52%) | cuDNN, 55.1 µs, 122 TFLOPS (49%) |
| | 4,096 | cuDNN, 85.9 µs, 313 TFLOPS (63%) | cuDNN, 165.5 µs, 162 TFLOPS (65%) |
| `down` 2,560 × 640 | 1,024 | b12x, 16.4 µs, 204 TFLOPS (41%) | b12x, 25.7 µs, 131 TFLOPS (53%) |
| | 4,096 | cuDNN, 82.9 µs, 162 TFLOPS (33%) | cuDNN, 105.5 µs, 127 TFLOPS (51%) |

What to take from it:

- **The 60% target is already what FlashInfer reaches on the large shapes.** At M = 4,096 the best backend is at 63–71%
  of peak on `qkvz`, `out` and `gu` in both formats. A kernel at exactly 60% would be
  slower than FlashInfer's best on those shapes; matching it takes about 63% on `qkvz` and 70% on `out`. The 60% target
  is written against peaks, not against this bar, so SHA-759 and SHA-776 should say which one they mean.
- **The small-K shape is far lower.** `down` (K = 640) is at 33% (NVFP4) and 51% (MXFP8) at M = 4,096. The traffic table
  makes memory traffic the first candidate: the 21 MB output against 0.9 MB of NVFP4 weights gives an ideal DRAM time of
  89.0 µs for the assumed traffic against a compute floor of 27.0 µs, and the measured 82.9 µs is close to the former.
  K = 640 is also only 10 `k64` steps per output tile in NVFP4, so tile fill and drain are a second candidate. Neither
  was profiled (unverified).
- **No backend wins everywhere, and `auto` leaves time on the table.** The fastest backend changes between b12x, cuDNN
  and cute-dsl by shape and M. On SM121 `auto` runs cuDNN for NVFP4 and b12x for MXFP8: at M = 4,096 that costs 1.25×
  on NVFP4 `qkvz` (1,360.7 against 1,089.2 µs) and 1.89× on MXFP8 `out` (1,382.2 against 732.1 µs)
  (probes:SHA-1261-flashinfer-3170/results/policy-cold-fi-077.txt, measured). The bar is the best backend per cell,
  not what `auto` returns.
- **MXFP8 on cc 12.1 has three backends, not four.** `mm_mxfp8` rejects `backend="cute-dsl"` on capability 121 and
  rejects every backend for `ba` (N = 96, "requires n >= 128 and k >= 128"); `mm_fp4`'s cute-dsl needs N and K divisible
  by 64, so it also skips `ba` (measured: same summary).

Caveats: FlashInfer takes FP4 and FP8 activations quantised before timing, so its time excludes that step; sparkforge
will have to quantise BF16 activations, or take them from the previous layer's epilogue. One run per backend and
version, 30 iterations, clocks unlocked, one model's shapes (K from 640 to 6,144). cuDNN is NVIDIA's closed library,
a bar to beat and not code to read (unverified: its terms were not read). b12x, cute-dsl and cutlass are FlashInfer
code, which the other playbooks cite as Apache-2.0.

## What the measurements say

The M = 1,024 and 4,096 rows above are the only prefill numbers for these formats on this GB10; everything else on this
page is arithmetic or a plan. The FlashInfer run also timed M = 1, 8, 32 and 128 (see [gemv-m1.md](gemv-m1.md) and
[gemv-m2-5.md](gemv-m2-5.md)); no prefill design decision has been drawn from those.

## Tried, and what happened

Nothing in sparkforge yet.

## Published, not yet tried on GB10

No published-work search has been done for prefill GEMMs: the Last checked date above covers only the FlashInfer
measurement. Before sizing SHA-759 or SHA-776, run the `gb10-kernel-planning` skill's lookup for sm_120 and sm_121
block-scaled GEMMs from 2025-01-01, as its first-check rule says for a page with no search behind it.

## Open questions

- **What does the 70% kernel on `out` look like?** FlashInfer's cuDNN backend reaches 70–71% of peak on `out` at
  M = 4,096 in both formats, and b12x is 1.9× slower than cuDNN on MXFP8 `out` at that M while it wins at M ≤ 128.
  Decision experiment (SHA-759, SHA-776): under Nsight Compute on spark-5, as root, capture the best backend's kernel
  for `out` at M = 4,096 in each format (tile shape, CTAs per SM, registers, issued `mma` shape, shared-memory stages),
  and write them into this page before choosing sparkforge's tile. If the best kernel issues the same `m16n8k64` and
  `m16n8k32` instructions the peaks use, the 70% is reachable with `mma.sync` and the design question is the tile.
- **Is the `down` shape (K = 640) worth a separate kernel, and does the 60% target apply to it?** It is at 33–51% of
  peak, the lowest of the four, and on paper it is memory-limited. 60% of peak is 44.9 µs in NVFP4, which needs fewer
  than 11.8 MB of DRAM traffic at the 262.6 GB/s peak against 23.4 MB assumed. Decision experiment (SHA-759, SHA-776):
  under Nsight Compute on spark-5, as root, capture FlashInfer's `down` kernel at M = 4,096 in each format and read
  `dram__bytes_read.sum`, `dram__bytes_write.sum` and `gpu__time_duration.sum` for the same launch. Compute
  (reads + writes) ÷ duration:
  - At or above 236 GB/s (90% of 262.6; chosen, not derived) the kernel is DRAM-limited whatever the split between
    reads and writes. For example, 10 MB written and 11.7 MB read in 82.9 µs is 262 GB/s.
  - Below 236 GB/s the capture alone does not decide: a lower rate can still be the sustainable rate for this mix of
    reads and writes. Measure that rate in the same session with a copy kernel that moves the same read and write bytes.
    If the kernel is within 10% of it (chosen, not derived) it is DRAM-limited, so 16.6 MB in 82.9 µs (200 GB/s)
    against a copy kernel that sustains 200 GB/s is DRAM-limited. If it is far below, tensor-pipe utilisation and stall
    reasons from the same capture are needed before blaming the tile or pipeline.
  - If DRAM-limited, the shape needs an explicit target; this page does not grant an exception to the 60% rule, and the
    ticket would have to.

  Then time sparkforge's first NVFP4 GEMM on `down` at M = 4,096 in the same session as FlashInfer's `down` kernel (the
  82.9 µs above was one unlocked-clock run and is only context) and report two numbers: the ratio to the same-session
  FlashInfer time and the percent of peak against 60%. Within 10% means at most 1.10 × the same-session time: 83 µs
  against a 76 µs reference (9.2% slower) qualifies and 90 µs against 76 µs (18.4% slower) does not, whatever the 82.9 µs
  historical figure says. It is a decision to defer tuning `down` and spend the effort on `qkvz` and `out`; it does not
  meet the 60% target.
- **Does the bar change with clocks locked or with the activation quantisation counted?** Neither was measured. Decision
  experiment: repeat the FlashInfer `qkvz` and `out` cells at M = 4,096 with clocks locked and with the activation
  quantiser inside the timed region, in one session.

## Measuring a prefill GEMM on GB10

1. Time with a cold L2 and a flush that reads, never writes ([../gb10.md](../gb10.md#measuring-on-gb10)), and run no
   `torch.profiler` in the process before the timings. The FlashInfer harness is
   probes:SHA-1261-flashinfer-3170/fi_gemm_backends.py.
2. Report TFLOPS (2 M N K over the time) and the percentage of the 498 or 249 TFLOPS peak, and name the backend and the
   FlashInfer version when quoting a bar.
3. Compare at the same M, N and K as the bars (M of 1,024 and 4,096; `qkvz`, `out`, `gu`, `down`), in one session
   with a same-session reference run of the FlashInfer cell.
4. Save the run with `tools/save-run.sh <ticket> <label> -- verify <config> --bench` once the kernel exists, and cite
   the run directory.
