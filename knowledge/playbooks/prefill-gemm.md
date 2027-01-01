<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->


# Playbook: prefill GEMMs (NVFP4 W4A4 and MXFP8, M of 1,024 and up)

MTP rows added 2026-12-30 from SHA-1433's runs (sparkforge `a3f66e7` and `2f4c448`; no new search of published work).
Last checked: 2027-01-01 (the grouped `gate_up` with two gate/up pairs a 512-thread block at BM 128, SHA-1588 at `4d939f6`, profiled with Nsight Compute and
timed against `d6eb91f`; published work searched 2026-12-30 to 2026-12-31 in SHA-1588's planning check, nothing newer found;
before that, 2026-12-30: the activation quantizers folded into the kernels before them, SHA-1457 at `c3390aa`, and nothing newer published; before that, the MoE layer's shared expert on the MXFP8 GEMMs, SHA-1349, and folded into three kernels, SHA-1429 at `2be2a63`; the MXFP8 GEMM built in SHA-776, changed and timed in SHA-1352, at `d6e46a2`, and that change re-timed in SHA-1353 on 2026-12-27; the grouped kernels as changed and timed in SHA-1323; profiled on spark-5 at sparkforge
`0aec3f1`, before that change, in SHA-1314; the BF16 GEMM at M = 16,384 measured in SHA-777 at `ee43c07`, run
probes:runs/2026-12-25-SHA-777-moe-prefill-layer-cycle5; published work searched for 2025-01-01 to 2026-12-20 in the
SHA-759 planning check, to 2026-12-24 in SHA-1314's, to 2026-12-25 in SHA-1323's and, for MXFP8, to 2026-12-26 in SHA-776's and SHA-1352's and to 2026-12-28 in SHA-1349's (nothing newer than FlashInfer PR 11292) and SHA-1429's (two ideas, below); FlashInfer 0.7.7 measured on
spark-5 in SHA-1261, added in SHA-1267; the Narrow Kernels post and the papers it cites, read 2026-12-24 in SHA-1318).
Labels and source names are defined in [../README.md](../README.md); hardware numbers are in [../gb10.md](../gb10.md).

**Scope:** the projections of Flash Next at prompt-chunk sizes: `y = x Wᵀ` with M tokens, FP4 (NVFP4, block 16) or
FP8 (MXFP8, block 32) weights and activations. SHA-759 is the NVFP4 W4A4 GEMM, built as Flash Next's grouped routed-expert kernels; SHA-777 wraps them in a checked
MoE-layer call that the chunk runner makes (SHA-1361); SHA-776 is the dense MXFP8 GEMM, which the chunk runner calls for GDN's and QSA's projections and the MoE layer for its shared expert (SHA-1349).
Decode GEMVs (M = 1) are in [gemv-m1.md](gemv-m1.md), MTP verify rows in [gemv-m2-5.md](gemv-m2-5.md), grouped MoE
prefill (SHA-777) in [moe-grouped-gemv.md](moe-grouped-gemv.md).

**In Flash Next the only NVFP4 matrices are the routed experts** (code: `configs/qwen3.8-flash-next-nvfp4.json`,
`quantization_config.quantized_layers`: the 48 `mlp.experts` groups are NVFP4 group 16; every attention, GDN and
shared-expert projection is MXFP8; the PLE n-gram table is NVFP4 but is a gather; the MTP layer's experts are
`W4A16_NVFP4`). So for this model SHA-759 is a grouped expert GEMM (`expert_gate_up` 1,280 × 2,560 and `expert_down`
2,560 × 640 per expert), not a dense one, and its rows depend on routing: see "Grouped expert GEMM at prefill" below.

## The limit

The compute floor is **t_compute = 2 M N K / peak**, with the measured `mma.sync` peaks of 498 TFLOPS (NVFP4 `m16n8k64`,
`kind::mxf4nvf4`) and 249 TFLOPS (FP8 `m16n8k32`). For `qkvz` (16,384 × 2,560) at M = 4,096 that is 690 µs in NVFP4 and
1,380 µs in MXFP8 (unverified arithmetic). The project target is 60% of each peak (`docs/kernels.md`, "Prefill kernels"
table).

The floor counts no memory traffic. A prefill GEMM also writes a BF16 output of 2 × M × N bytes, which for `qkvz` at
M = 4,096 is 134 MB against 23.6 MB of NVFP4 weights (unverified arithmetic), so the smaller shapes may be limited by
DRAM and not by the tensor cores. No DRAM counter has been read for a dense cell here; see `down` under "Open questions".
The grouped kernels' counters are under "Where the 16K layer's time goes".

## Current best on GB10

sparkforge has no dense NVFP4 prefill GEMM; its MXFP8 one has its own section below. Its BF16 GEMM reaches 65.6–75.1 TFLOPS at M = 2,048 against
cuBLAS's 81.3–100.8 (measured: PR #27, SHA-751, `docs/kernels.md`).

At M = 16,384 the same BF16 template runs Flash Next's MoE-layer router (SHA-777). Until SHA-1349 it also ran the shared
expert's two GEMMs, on a BF16 copy of their weights; those now run on the MXFP8 GEMMs below. All three were on a 128 × 256 × 32 tile
with 3 stages, 92,160 B of shared memory and 8 warps (code: `plan_moe_prefill_layer` in `src/plan.rs`). Measured:
`verify --bench --moe-routes` on spark-5 (GB10, driver 580.178.04, CUDA 13.0.88, 2026-12-25, vLLM lane resident and
idle) at sparkforge `ee43c07`, run probes:runs/2026-12-25-SHA-777-moe-prefill-layer-cycle5. Each GEMM timed alone
rotates copies of its own weights spanning 3 × L2 (the shared `gate_up` 12 copies of 6.6 MB, `down` 24 of 3.3 MB; the
earlier 2026-12-24 run rotated 8 copies of both together for each, 50 and 25 MiB, and read 1,564 and 883 µs):

| GEMM | N × K | output | time | TFLOPS | weight copies |
|---|---|---|---|---|---|
| `gemm_moe_router` | 512 × 2,560 | f32 | 995 µs | 43 | 29 |
| `gemm_moe_shared_gate_up` (removed) | 1,280 × 2,560 | BF16 | 1,505 µs | 71 | 12 |
| `gemm_moe_shared_down` (removed) | 2,560 × 640 | BF16 | 879 µs | 61 | 24 |

The MTP layer's two products use the same BF16 template at a block of 2,048 prompt positions (SHA-1433; measured:
probes:runs/2026-12-29-SHA-1433-kernels-bench at `a3f66e7`, GPU and CPU not shared): `gemm_mtp_fc`, 8,192 × 2,560 × 2,560, 1,569 µs
(68.4 TFLOPS), and `gemm_mtp_qsa_in_proj`, 2,048 × 13,952 × 2,560, 2,343 µs (62.4 TFLOPS). They replaced GEMVs of 8 rows, and the
whole pass over 16,383 positions takes 54 ms (measured: probes:runs/2026-12-30-SHA-1433-final-16k-mtp4-t1 and `-t2`), against
4,523 ms for the whole layer 8 rows at a time (measured: SHA-775's run at `410a89b`). Two changes made that difference together: stopping after
the last cache write, and the larger blocks.

The router has read 888 to 995 µs across SHA-777's runs with its code unchanged; 995 is the high end.

The router is the slowest per FLOP, and why is not profiled. Two candidates: at 92,160 B only one CTA fits an SM, so
its 256 CTAs are 5.33 waves on 48 SMs, the last a third full (arithmetic; `gate_up`'s 640 are 13.3 waves); and its f32
output is 33.5 MB, twice a BF16 one. SHA-777's planning check had predicted about 0.6 ms at 70 TFLOPS (unverified
arithmetic then; measured 0.89 to 1.0 ms now). Decision experiment: an Nsight Compute run of `gemm_moe_router` at M = 16,384
for achieved occupancy, tail-wave time and DRAM write bytes.

### sparkforge MXFP8 (SHA-776, SHA-1352)

Measured: `verify --bench` on spark-5 (GB10, driver 580.178.04, CUDA 13.0.88, 2026-12-26, vLLM lane resident and serving
nothing) at sparkforge `d6e46a2`, medians [range] of 3 runs, each run the median of 7 launches timed alone after an L2
eviction, probes:runs/2026-12-26-SHA-1352-scale16-m4096-r1 to -r3 and -m16384-r1 to -r3. The percentage is of 249 TFLOPS.
The quantizer is not in the GEMM's time, as it is not in FlashInfer's below.

| linear | N × K | M = 4,096 | M = 16,384 |
|---|---|---|---|
| `gdn_in_proj` | 16,480 × 2,560 | 2,000 µs [1,996–2,030], 69% | 7,936 µs [7,772–7,990], 70% |
| `gdn_out_proj` | 2,560 × 6,144 | 787 µs [787–794], 66% | 2,937 µs [2,932–2,950], 70% |
| `qsa_in_proj` | 13,952 × 2,560 | 1,691 µs [1,685–1,741], 69% | 6,778 µs [6,403–7,134], 69% |
| `qsa_o_proj` | 2,560 × 6,144 | 794 µs [789–795], 65% | 2,938 µs [2,937–2,949], 70% |
| `shared_gate_up` | 1,280 × 2,560 | 170 µs [170–173], 63% | 614 µs [611–614], 70% |
| `shared_down` | 2,560 × 640 | 117 µs [117–119], 46% | 493 µs [493–499], 44% |

- **Design:** hardware block scaling (`mma.sync kind::mxf8f6f4.block_scale` m16n8k32), one 128 × 128 × 64 tile for every
  shape, 2 stages of TMA box copies, 8 warps, 16-byte scale copies every 512 values of K (4-byte ones every 128 for
  `shared_down`, whose rows hold 20 scale bytes), 40,976 B of shared memory (34,832 for `shared_down`), two blocks per SM, N walked in groups whose
  weights fit half of L2, and the output tile transposed through shared memory. 128 registers a thread and 0 bytes of
  spill (measured: probes:SHA-1352-mxfp8-scale-copies/registers.txt).
- **Against FlashInfer 0.7.7's best MXFP8 backend at M = 4,096** (table below, another session): `gdn_in_proj` takes 8%
  less time than b12x on a slightly smaller N (16,384). cuDNN is still faster on the other three: 732 µs on
  2,560 × 6,144 (7% less), 165.5 on 1,280 × 2,560 (3% less) and 105.5 on 2,560 × 640 (10% less).
- **`shared_down` cannot reach 60%.** At 16,384 rows it reads 10.8 MB of activations and 1.7 MB of weights and writes
  83.9 MB of BF16, 96 MB in all: at least 367 µs at 262.6 GB/s, so at most 59% of peak (arithmetic).
- **`quant_mx8_rows`** (BF16 to E4M3 with a UE8M0 scale per 32): 488 µs for 16,384 × 2,560, 1,207 for × 6,144 and 99 for
  × 640, about its DRAM floor of 3 bytes a value (arithmetic: 479 µs for the first).
- **In the MoE layer (SHA-1349):** the shared expert's whole stage at 16,384 tokens (quantize x, `gate_up`, `silu_mul`,
  quantize, `down`, gated write) takes 3.15–3.30 ms a layer, against 3.81–3.84 on the BF16 copy, 3 alternating runs each
  (measured: probes:runs/2026-12-28-SHA-1349-r*). 48 layers: 156.9 ms against 183.5, 14% less, and 471.9 MB of copies
  gone. The plan had predicted 0.70 ms a layer; the median gain is 0.55.
- **Folded into three kernels (SHA-1429):** the same stage takes 1.74–1.81 ms a layer against 3.20–3.27, three alternating runs
  each: 84.0 ms over 48 layers against 154.5, 46% less (measured: probes:runs/2026-12-29-SHA-1429-r5-*, -r6-* and -r8-*; r7 is
  left out because its `main` run shared the CPU). Timed alone, medians: `quant_mx8_rows_gate` 583 µs, `gemm_shared_act` 662 µs
  (162 TFLOPS) and `gemm_shared_down_gated` 532 µs (101 TFLOPS). SHA-1457 replaced the first with `quant_mx8_fp4_rows_gate`. Every rounding is kept, and the output is bit for bit that of
  the six kernels.
- **The quantizers folded into the kernels before them (SHA-1457):** a cold 16,384-token prompt takes 2,629 ms to its first token, against 2,730 and
  2,729 on `main` (`7fc8566`) in the same session (measured: probes:runs/2026-12-31-SHA-1457-ttft-change-2, `-ttft-main-1` and `-3`; three more runs had other
  CPU work, and agree within 9 ms). Every output byte is the separate quantizers'. Stages alone, medians of 3 alternating runs (measured:
  probes:runs/2026-12-31-SHA-1457-r1-*, `-r2-*` and `-r3-*`); the first three pair two kernels timed apart:

  | stage at 16,384 tokens | before | after | layers | saved a prompt | registers, blocks per SM (after) |
  |---|---|---|---|---|---|
  | `gdn_prefill` and its quantizer | 3,480 + 1,295 µs | 3,492 µs | 36 | 46 ms | 128, 1 |
  | the attention mixer's `hc_prefill_up` and its quantizer | 2,251 + 519 µs | 2,056 µs | 48 | 34 ms | 128, 2 |
  | `qsa_prefill_attention` and its quantizer | 13,345 + 1,295 µs | 13,521 µs | 12 | 13 ms | 168, 2 |
  | the MoE layer: `quant_fp4_rows` merged into the shared expert's quantizer | 960.0 ms for 48 | 945.1 ms | 48 | 15 ms | 40, 6 |

  The rows add up to about 108 ms (arithmetic), and the whole prompt gained about 100. A stage's arithmetic for the rounding is almost free: what goes
  away is the BF16 write and the read after it. `hc_prefill_up_mx8` uses all the registers that two blocks per SM allow.
- **Error:** 3.8e-3 at most for every K (640, 2,560, 6,144), which is BF16 output rounding (2⁻⁸ = 3.9e-3).

### sparkforge grouped NVFP4 W4A4 routed experts (SHA-759, SHA-1323, SHA-1455)

Measured: `verify --bench --moe-routes` on spark-5 (GB10, driver 580.178.04, CUDA 13.0.88, 2026-12-29, vLLM lane
resident and serving nothing), medians of 3 runs, probes:runs/2026-12-30-SHA-1455-tail-pair*-change (2K: 2 runs of
the prototype at the same shape, in an earlier session that read 2–4% faster, probes:runs/2026-12-29-SHA-1455-r6-zs5 and
-r7-zs5). Layer 47's routes
replayed from the 14,568-token prompt (16K repeats its first 1,816 tokens), random experts with the checkpoint's scale
spread, launches rotated over expert-table copies so the weights come from DRAM. Floor: the touched experts' bytes at
262.6 GB/s. TFLOPS counts routed rows only.

| tokens | BM | `quant_fp4_rows` | `gate_up` | `down` (BF16 atomics) | layer | floor (experts) |
|---|---|---|---|---|---|---|
| 2,048 | 64 | 163 µs | 3.72 ms, 36 TFLOPS (7%) | 2.04 ms, 33 TFLOPS (7%) | 5.83 ms | 3.99 ms (379) |
| 4,096 | 64 | 123 µs | 4.59 ms, 59 TFLOPS (12%) | 2.75 ms, 49 TFLOPS (10%) | 7.41 ms | 4.29 ms (407) |
| 16,384 | 128 | 494 µs | 8.05 ms, 133 TFLOPS (27%) | 8.18 ms, 66 TFLOPS (13%) | 16.81 ms | 4.59 ms (436) |

- **Against vLLM:** b12x takes 36.8 ms a layer for the 14,568 tokens (4 chunks of 4,096); the grouped kernels take
  16.81 ms for 16,384 in one chunk, 2.46× less per token.
- **Over the 48 layers at 16K:** 833.4 ms [829.1–833.8], from 863.3 [858.7–864.2] on `main` (`777fcc3`) in the same
  session, three alternating pairs. One layer went from 17.46 ms [17.42–17.52] to 16.81 [16.78–16.85], and at 4K from
  8.05 [7.98–8.19] to 7.41 [7.34–7.46]. A session a few hours earlier read both sides 3–4% faster over the 48 layers (830.6 to 806.4,
  probes:runs/2026-12-*-SHA-1455-pair*), so compare within a session.
- **A short block copies only the rows it has.** In that earlier session it copied its last row into every unused slot: 42%
  more row copies at 4K and 11% at 16K on layer 47's routes. Leaving them out gained nothing measurable: `down` was 0.66 ms
  under its own session's `main` at 4K before, and 0.64 after. That L2 already held the repeated row is an inference.
  The products still read all 64 slots, so the unused ones are zeroed, which costs nothing measurable either: over the 48 layers
  824.6 ms [824.0–828.9] with the zeroing and 826.4 [824.2–830.0] without (probes:runs/2026-12-30-SHA-1455-zero-pair*).
- **Against the floor:** 3.7× at 16K, 1.7× at 4K. Neither GEMM is near its compute or DRAM limit: `gate_up` at 27% of
  peak and `down` at 13%. `down` (K = 640, ten 64-wide K steps a tile) takes longer than `gate_up` with half the FLOPs.
- **`down`'s error is its BF16 adds' rounding.** At `a1235d4`, `--seed 6` read 1.5748e-2 at 4,096 tokens, over
  `verify`'s 1/64 = 1.5625e-2. That value is one of the nine the token's ten adds can leave, depending on their order, and
  uses 18% of their rounding bound: the running sum can reach about 27, where a BF16 step is 0.125, and ends near 14.7
  (measured: probes:SHA-1346-atomic-bound). Since SHA-1346 `verify` holds the atomic path to that bound at every token
  and column. The old limit also passed a `down` that skips one row's add, at 2,048 and 4,096 tokens.
- Design: 8 warps, BN = BK = 128, two blocks per SM. `gate_up` had 2 stages at BM = 128 (43,008 B of shared memory) until SHA-1588,
  and has 3 at BM = 64 (46,592 B). Since SHA-1588, at BM = 128 one 16-warp block an SM takes two adjacent gate/up pairs over the
  same rows, 3 stages, 93,184 B: `gate_up` 7.54 ms [7.53–7.70] against 7.86 [7.70–7.87] over five pairs, and a cold 16K prompt
  20 ms faster ("Tried", SHA-1588). `down` keeps 64 rows' whole activations in shared memory beside 2 weight stages (43,776 B) and walks
  its N group, at most 5 tiles. At most 128 registers a thread. cp.async, the decode GEMV's packed experts read directly, each token
  quantized once per layer. In `gate_up`'s epilogue the gate warps write their values to shared memory and the up warps
  replace them with SiLU(gate) × up (BM × 68 f32). `down` reads its rows' token indices once and adds with `red`. Every
  kernel has 0 bytes of spill at BM 64 and 128 (the driver's compile: 128 registers for `gate_up` and 112 for `down` at
  BM = 128, 111 and 114 at BM = 64).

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
- **The small-K shape is far lower.** `down` (K = 640) is at 33% (NVFP4) and 51% (MXFP8) at M = 4,096. Two candidates,
  neither profiled (unverified): memory traffic, since the BF16 output is 21.0 MB against 0.9 MB of NVFP4 weights; and
  tile fill and drain, since K = 640 is only 10 `k64` steps per output tile in NVFP4. One measured fact bears on the
  first: the harness counted 23,367,680 bytes (weights, scales, activation and output) for cuDNN NVFP4 `down` at
  M = 4,096, which in 82.9 µs is 281.9 GB/s, above the 262.6 GB/s streaming peak (`results/fi-077/results.jsonl`). If
  that byte count is right, fewer bytes than that reached DRAM; where the rest was served from was not measured.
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

### Grouped expert GEMM at prefill (Flash Next, SHA-759 and SHA-777)

**Rows per expert, from live routes** (measured: probes:SHA-759-moe-prefill-routes/README.md, CPU analysis of lab
`data/moe-routes/` at `fd48d80`, one 14,568-token real-text prefill captured inside vLLM, layers 0–47):

| scope | experts touched | median rows per expert | busiest expert | padding at BM = 32 / 64 / 128 | M-tiles per touched expert at BM = 128 |
|---|---|---|---|---|---|
| 4,096-token chunk | 462.5 (357–500) | 36 | 1,977.5 (670–4,093) | 17.1% / 31.1% / 49.8% | 1.39 |
| whole 14,568-token prompt | 499.5 (436–510) | 128.5 | 6,259 (2,589–14,352) | 5.3% / 10.6% / 20.2% | 2.85 |

**vLLM's kernel on this GB10** (measured: lab:REPORT.md §13.11, b12x `MoEDynamicKernelSilu`, routed experts only): 9.2 ms
per 4,096-token layer-chunk on captured real routes, 8.95 ms under Nsight Compute, against a floor of about 6.2 ms. It
reads 1.47 GB of unique weights and activations per call, fills L2 from DRAM at 178 GB/s, gets a 72% L2 hit rate and
11% tensor-pipe activity. More pipeline stages (2 to 4) and removing its hand-off barriers changed nothing. Over the
14.5K prompt its 196 launches took about 1.8 s of a 5.43 s prefill (lab estimate).

**What one 16K chunk could reach** (unverified arithmetic from the rows above, the planner's 2.765 MB per expert per
layer (`docs/performance.md`, 1,327.1 MB for 10 experts × 48 layers) and 9.83 MFLOP per routed row):

- **DRAM:** the 14,568-token prompt as one chunk touches 499.5 experts, 1.38 GB, so 5.3 ms per layer at 262.6 GB/s.
  The same tokens in 4,096-token chunks read about 4 × 1.28 GB.
- **Tensor cores:** 145,680 routed rows are 1.43 TFLOP per layer: 2.9 ms at the 498 TFLOPS peak, 3.6 ms with BM = 128
  padding (3.2 ms at BM = 64), and 6.0 ms at 60% of peak with BM = 128.
- **So at 16K the layer is balanced, not compute-bound.** The DRAM floor (5.3 ms) and compute at 55–65% of peak meet,
  and a kernel near the floor has to stream one expert's weights while the tensor cores work on another's. SHA-777's
  text says the compute floor dominates at 16K; this arithmetic says it does only below about 55% of peak.
- **The down projection may decide it.** `down` (K = 640) is a third of the FLOPs, and the best dense FlashInfer kernel
  reaches 33–41% of peak on that shape (table above). At 35% for `down` and 60% for `gate_up` the compute alone is
  5.9 ms, above the DRAM floor.
- **Against vLLM:** 4 × 9.2 = 36.8 ms per layer for the same 14.5K tokens, about 7× the 5.3 ms floor.

**The checkpoint's static activation scales** (measured: probes:SHA-759-moe-prefill-routes/input_scales.txt, all
48 × 512 × 3 `input_scale` and `weight_scale_2` scalars of snapshot `6909a5bed089`, read on the CPU):

- **gate and up share one `input_scale` per layer, the same for all 512 experts** (max/min 1.00 in every layer; 0.0030
  to 0.0183 across layers), and gate and up share `weight_scale_2` for every expert. Quantizing each token to NVFP4
  once per layer, before the gather, is therefore exact against the checkpoint's calibration: 16K quantized rows per
  chunk instead of 160K routed rows. The f64 reference quantizes the same way. A fused `gate_up` GEMM applies one global
  weight scale per expert in its epilogue.
- **`down`'s `input_scale` differs per expert:** max/min across a layer's experts is 5.1× to 113.7× in layers 0–46 and
  742.6× in layer 47. A layer-wide maximum, as FreeToken PR #736 uses, would cost a median of 1.47 bits of E4M3
  block-scale headroom per expert (worst 9.54 bits). The `gate_up` epilogue requantizes its SiLU·mul output with the
  tile's own expert's `down` scale; each M-tile belongs to one expert, so this costs one scalar load per tile.
- **Every routed-expert weight scale is a normal E4M3** (measured: probes:SHA-759-moe-prefill-routes/scale_bytes.txt,
  all 7.55e9 `weight_scale` bytes of the 48 layers: no zero, subnormal, NaN or negative byte). The loader's S0E5M3
  scales (normal byte + 0x40, code: `src/repack.rs`) therefore go back to the UE4M3 `mma` needs with one subtract of
  `0x40404040` per 4 scales. A checkpoint with zero or subnormal scales would need a slower path; the loader can count
  them at load time.

**The prefill GEMM reads the decode GEMV's packed weights** (measured:
probes:SHA-759-moe-prefill-routes/packed-mma/README.md, spark-5, CUDA 13.0, lane up and idle, three runs). The loader
keeps one copy of the experts (about 68 GB) in the decode GEMV's layout: 16 K × 64 N tiles in lane order, scales
`(K/16, N)` as S0E5M3 (code: `src/load_plan.rs`, `src/repack.rs`). A one-expert `m16n8k64` kernel reading that layout
matches the same kernel reading the checkpoint layout bitwise, and both match an f64 reference to 8.2e-8 of the terms'
size. How:

- One 128-bit shared load gives a thread 4 B registers, one `prmt` each (selectors `0x5140`, `0x7362`), for 4 N columns
  `q + 16 s`. The epilogue relabels the columns.
- Inside each 16-value block the K order comes out as `[0,1,2,3,8,9,10,11,4,5,6,7,12,13,14,15]`. Activations must be
  stored in the same order (bytes `[0,1,4,5,2,3,6,7]` of each 8), which the once-per-layer quantizer does for free.
- Packed tiles go to shared memory 544 bytes apart, so the two K-tiles a quarter-warp reads land 64 bytes apart in the
  banks.
- A scale word is 4 byte loads and the subtract above.

Against the checkpoint layout in the same kernel (BM = BN = BK = 128, 3 stages, 8 warps, weights in L2), the packed
layout is 10–22% faster on `gate_up` (1,280 × 2,560) and 3–10% slower on `down` (2,560 × 640), at M = 128, 2,048 and
16,384. Why is not profiled: the likely causes are global-load locality for `gate_up` and the byte-wise scale gather for
`down` (unverified). That untuned tile reaches 201–226 TFLOPS at M = 16,384, 40–45% of peak. Neither a second copy of
the experts nor a change to the decode GEMV (SHA-916) is needed.

### Where the 16K layer's time goes (SHA-1588, the kernels SHA-1323 and SHA-1455 shipped)

**A third of each grouped kernel's samples wait for the next K step's copies, and nothing is saturated.** Measured on
spark-5 (GB10, driver 580.178.04, CUDA 13.0.88, Nsight Compute 2025.3.1, clocks not locked, vLLM lane resident and idle,
2026-12-31), sparkforge `d6eb91f` (the kernels before SHA-1588's `gate_up`), layer 47's replayed routes, the first 16K
launch of each kernel with a cold L2, and all ten `down` launches back to back with the cache as the last launch left it:
probes:SHA-1588-moe-prefill-ncu/README.md. ncu times run about 1.2x the bench: use the bench for times and these for
shares and bytes. SHA-1314's counters for the kernels before SHA-1323 are in probes:SHA-1314-prefill-ncu/README.md.

| 16K launch | `gate_up` | `down` (1 of 10) | `down`, all ten | `gate_up`, SHA-1588 (512 threads) |
|---|---|---|---|---|
| ncu time | 7.81 ms | 0.86 ms | 9.23 ms | 7.39 ms |
| registers, blocks per SM, warps active | 128, 2, 31% | 112, 2, 32% | | 128, 1, 33% |
| tensor pipe (instructions x 4 / active SM cycles) | 33% | 14% | | 36% |
| DRAM read (`lts__d_sectors_fill_sysmem` x 32 B) | 1,008 MB, 129 GB/s | 113 MB, 131 GB/s | **1,134 MB** | 1,009 MB, 136 GB/s |
| L2 reads, hit rate | 7,395 MB, 86% | 353 MB, 78% | 3,530 MB | **4,988 MB**, 80% |
| ncu speed of light: L2 / SM | 54% / 40% | 46% / 27% | | |
| warp samples: prologue / K-loop loads / K-loop math / epilogue | 4 / **61** / 25 / 10% | 17 / **52** / 31 / 0.1% | | 6 / 43 / 37 / 14% |
| samples on the K step's `wait_group` and barrier | **31%** | **35%** | | 16% |
| K-loop stalls: long scoreboard / MIO / math pipe | 21.4 / 11.7 / 7.5% | 20.2 / 8.8 / 2.3% | | 6.8 / 15.5 / **20.7%** |

- **Both kernels are bound by load latency at their tile shapes (inference from the stall reasons).** DRAM runs at half
  the 262.6 GB/s peak, L2 at about half its peak, the tensor pipe at a third and a seventh. With 2 stages only one
  stage's copies overlap the math, and a third stage does not fit two blocks on an SM.
- **`down`'s output stage is solved.** 0.1% of its samples, against 63% before SHA-1323's single index read and `red`.
- **The ten `down` launches keep nothing for each other in L2 (measured).** Back to back, each still fills 113 MB from
  DRAM, as a cold one does; about 59 MB of it is the intermediate, read again by each of the ten N groups (590 MB of
  1,134). SHA-1314's estimate of 2.36 GB a layer, 9.0 ms at 262.6 GB/s, is therefore what the real sequence moves too.
- **Global loads use 11.8 (`gate_up`) and 13.9 (`down`) of each 32-byte sector they fetch from L2** (ncu's memory
  table). The 8-byte scale copies are one cause; the rest was not split.
- **One 16-warp `gate_up` block an SM (shipped at BM 128 in SHA-1588) removes most of the wait for global data** (long
  scoreboard 21.4 to 6.8% of samples, L2 reads down a third) **and moves the stall to the tensor pipe and the copy
  queue**: math-pipe throttle 7.5 to 20.7% with the pipe 36% busy on average, MIO 11.7 to 15.5%. That the block's
  16 warps reach the copies and the `mma` in step, where two blocks had staggered them, is an inference; issuing the copies
  between the two `mma` steps (v2 in "Tried") made it slower.

## Tried, and what happened

For the MXFP8 GEMM, in SHA-776's prototype (measured on spark-5, 2026-12-26, probes:SHA-776-mxfp8-prefill-gemm/proto; one
configuration repeated within a session differed by up to 24%, so read only the large gaps):

- **Scaling in software caps the kernel near 60% of peak.** Each 32-value block needs its own product before it can be
  scaled, so the accumulator is written twice as often. Hardware block scaling removes the cost.
- **16-byte `cp.async` loads cap it at 41–52%** with everything else removed; TMA box copies replaced them. With neither
  software scaling nor `cp.async` loads the loop runs at 90%, and at 96% without stores.
- **Many small warp tiles (24–32 warps) spill registers** and ran at 8–35%.
- **Out-of-bounds TMA rows arrive as zeros,** so a ragged M and an N of 128.75 tiles need no code of their own.
- **Where the rest of the peak goes** (same prototype, one cost removed at a time, wrong results, `bounds-hw-1.txt`; % of
  249 TFLOPS at M = 4,096 / 16,384). It runs a few points below the shipped kernels, so read the differences:

  | variant | `in` | `out` | `gate_up` | `down` |
  |---|---|---|---|---|
  | 4-byte scale copies | 65 / 68 | 60 / 64 | 59 / 65 | 45 / 43 |
  | no stores to global memory | 69 / 69 | 62 / 65 | 61 / 67 | 57 / 64 |
  | operands always from L2 | 74 / 74 | 64 / 66 | 64 / 72 | 49 / 51 |
  | no scale loads | 74 / 78 | 72 / 77 | 69 / 74 | 48 / 45 |
  | no loads at all | 86 / 86 | 84 / 89 | 77 / 84 | 62 / 55 |

**16-byte scale copies in the shipped kernels (SHA-1352,** measured again in SHA-1353 on spark-5, 2026-12-27,
probes:SHA-1353-prefill-bench-noise, `ab-1.txt`). The kernels before and after PR #178 in one process on the same
buffers, 12 processes of 40 launches each, judged by the rule in [../README.md](../README.md), "Comparing two builds of
one prefill kernel". Less time, with the 1/64-a-side interval:

| linear | M = 4,096 | M = 16,384 |
|---|---|---|
| `gdn_out_proj` | 6.8% [6.5, 7.0] | 6.9% [6.5, 7.3] |
| `qsa_o_proj` | 7.0% [6.8, 7.3] | 7.0% [6.9, 7.3] |
| `gdn_in_proj` | 2.0% [1.9, 2.1] | 2.6% [1.9, 3.3] |
| `qsa_in_proj` | 2.4% [2.2, 2.5] | 2.9% [2.4, 3.4] |
| `shared_gate_up` | 3.2% [2.9, 3.5] | 2.3% [2.1, 2.5] |
| `shared_down` (4-byte copies, unchanged) | same: at most 0.3% either way | same: at most 0.2% either way |

- **SHA-1352's own series could not show three of these** (`gdn_in_proj` and `qsa_in_proj` at 16,384, `shared_gate_up` at
  4,096; probes:SHA-1352-mxfp8-scale-copies). They took medians of 7 launches, and these kernels slow down for a few ms in
  every 20 on spark-5 ([../bench-timing.md](../bench-timing.md)).
- **The prototype's 8–12% overstated it.** Its 4-byte copies multiplied by a run-time K. With N and K compiled in, as the
  shipped kernels have them, its 4-byte form is about 4% faster at M = 4,096 and its 16-byte form is unchanged (three
  rounds on `gdn_in_proj`, `compiled-shape.txt`).

In SHA-1588 (measured on spark-5, GB10, driver 580.178.04, CUDA 13.0.88, 2027-01-01; `verify --bench --moe-routes
--prefill-tokens 16384` in alternating pairs against `main` at `d6eb91f`, lane resident and idle, runs with `gpu_shared: no` and
`cpu_shared: no`; patches, `series.sh` and `table.py` in probes:SHA-1588-moe-prefill-ncu/variants, runs
probes:runs/2026-12-31-SHA-1588-v1-* to 2027-01-01-SHA-1588-v4r-*; ms, median [range] of the clean runs). `gate_up` with more
warps over the same rows, from the counters in "Where the 16K layer's time goes":

| variant | clean pairs | 4K layer | 16K `gate_up` | 16K `down` | 16K layer |
|---|---|---|---|---|---|
| v1: two gate/up pairs a 512-thread block, one block an SM, at BM 64 and 128 | 2–3 | 6.95 → 7.07 | 7.82 → 7.58 | 8.12 → 8.16 | 16.32 → 16.31 |
| v2: v1, each stage's copies issued between the two `mma` steps | 3–4 | 6.97 → 7.08 | 7.81 → **8.00** | 8.24 → 7.95 | 16.67 → 16.46 |
| v3: v1 at BM 128 only, and `down` as one 16-warp block, 4 stages (87,552 B) | 4 | 7.23 → 7.21 | 7.99 → 7.71 | 8.25 → 8.22 | 16.71 → 16.51 |
| **v4, shipped: v1 at BM 128 only** (BM 64 keeps one pair) | 5 | 7.08 → 7.08 | 7.86 [7.70–7.87] → **7.54** [7.53–7.70] | 8.17 → 8.02 | 16.35 → 16.40 |

- **The wide `gate_up` is faster in every clean pair at 16K (11 of 11 over v1, v3 and v4), by 0.09 to 0.47 ms.** At 4K (BM 64)
  it gained nothing and the layer read 0.1 ms slower, so the planner takes two pairs only at BM 128.
- **Issuing the copies between the `mma` steps made it slower** (v2). **A 16-warp `down` gained nothing** (v3): 8.25 against
  8.22 ms.
- **The layer bench does not show the gain, and the prompt does.** Its layer times drift by about 0.2 ms from run to run, as
  much as the gain: with the lane stopped, `gate_up` read 7.86 and 7.80 ms against 8.06 and 8.09, and the layer 16.85 and 16.72
  against 16.90 and 16.67 (runs `-alone-*`). A cold 16K prompt (`generate`, the harness prompt, page cache dropped, one stop of
  the lane, probes:SHA-1588-moe-prefill-ncu/ttft.sh) took 2,602 to 2,611 ms against 2,622 to 2,629 on `main` in four
  alternating pairs, 16 to 22 ms less in each, and 2,559 to 2,569 warm against 2,573 to 2,589; 48 layers × 0.25 ms predicts 12.
  Six of those eight runs saw 1.3 to 2.1 cores of kernel and monitoring work in one or two readings during the checkpoint load,
  none during the prompt (runs `-ttft-*`).
- **The shipped kernel's counters** (v1's, at BM 128) are in "Where the 16K layer's time goes": the copies wait less, and the
  tensor pipe and the copy queue now stall it. Lowering that is open.

In SHA-1455 (measured on spark-5, 2026-12-29, `verify --bench --moe-routes`, lane resident and idle, runs with
`gpu_shared: no` and `cpu_shared: no`; prototype patch, variants and `table.py` in probes:SHA-1455-down-tiles, runs
probes:runs/2026-12-*-SHA-1455-r1 to -r9; ms, median [range], one run where no range is given). `down`, by how a block
gets its rows and how many N tiles it walks:

| variant | runs | 4K | 16K |
|---|---|---|---|
| before (a block per N tile, group 10 at 4K and 2 at 16K) | 7 | 3.36 [3.26–3.43] | 8.71 [8.48–8.84] |
| 2 tiles a block, rows gathered again for each | 3 | 3.27 [3.24–3.40] | 9.09 [9.06–9.14] |
| 64 rows' activations kept in shared memory, 2 tiles a block | 5 | 3.14 [3.04–3.20] | **8.07** [7.76–8.08] |
| kept, group 4, one block walks it | 4 | 2.62 [2.58–2.75] | 9.35 [9.31–9.38] |
| kept, group 5, one block walks it | 3 | **2.66** [2.64–2.70] | 10.03 [10.01–10.03] |
| group 4, a block per tile | 3 | 3.05 [3.00–3.13] | 9.82 [9.74–9.92] |
| group 4, 2 tiles a block, rows gathered again | 3 | 2.87 [2.85–2.87] | 10.00 [9.97–10.04] |
| group 4, 4 tiles a block, rows gathered again | 3 | 2.81 [2.79–2.84] | 10.36 [10.34–10.41] |

Bold is what the planner now picks at that size. Groups 4 and 5 are level at 4K.

At 2K and 8K, two runs each, the kept form walking its whole group:

| | before | G = 2 | 4 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| 2K | 2.45 (G 20) | 2.29 | 2.13 | **2.04** | 2.21 | 2.52 |
| 8K | 4.99 (G 5) | 4.38 | **4.30** | 4.46 | 5.62 | 6.62 |

- **Chaining alone does not pay at 16K; keeping the activations does.** At 4K chaining gains up to
  0.24 ms (group 4); at 16K it costs 0.2 to 0.5. The kept form took 0.6 ms off `down` at 16K at the same group. That the
  saving is the repeated row reads is an inference: no counter was read.
- **The best group is not one share of L2.** Its accumulator slice is 2.5 MiB at 2K and 8 MiB at 8K and 16K. The planner
  takes at most a third of L2 and at most 5 tiles. Why a longer walk costs more at 2K is unknown.
- **Experts wider than Flash Next's may not fit.** 64 rows of K = 1,152 (Inkling 2 mini) with two weight stages need
  62,208 B, over the 50,176 B two blocks an SM allow, so its `down` still gathers rows for each tile.

`gate_up` in rounds 1 to 5. "No rows" and "no weights" skip those loads (wrong results, bounds only):

| variant | runs | 4K | 16K |
|---|---|---|---|
| shipped | 5 | 4.50 [4.46–4.54] | 7.87 [7.80–8.03] |
| bound: no rows | 4 | 4.09 [4.08–4.10] | 6.20 [6.18–6.25] |
| bound: no weights | 4 | 2.01 [2.00–2.04] | 5.82 [5.72–5.84] |
| bound: neither | 1 | 1.56 | 3.98 |
| one warp copies weights in bulk, completion by mbarrier | 3 | 5.10 [5.09–5.17] | 9.08 [9.04–9.10] |
| weights prefetched into L2, 2 k-blocks ahead | 3 | 4.29 [4.28–4.32] | 8.22 [8.18–8.30] |
| the same, 4; 8 ahead | 1 | 4.50; 4.47 | 8.45; 8.67 |

- **Weight loads cost at most 2.0 ms of `gate_up` at 16K and 2.5 at 4K, and neither idea recovered them at 16K.** Bulk copies
  were slower at both sizes. Prefetching 2 ahead took 0.2 ms off at 4K and added 0.35 at 16K. Nothing shipped.

In SHA-1323 (measured on spark-5 as in "Current best"; patches, runner and table in probes:SHA-1323-two-blocks, runs
probes:runs/2026-12-25-SHA-1323-r*). Whole layer in ms, median [range]. A run counts only if the vLLM lane served no
token and no other sparkforge ran during it:

| variant | runs | 4K | 8K | 16K | 32K | 48 layers at 16K |
|---|---|---|---|---|---|---|
| before (one block, 4 stages) | 3 | 9.04 | 13.49 | 21.29 [21.12–21.51] | 43.02 | 1,050.4 [1,047.7–1,056.4] |
| `down` reads its indices once and adds with `red` | 3 | 8.59 | 12.24 | 18.50 [18.33–18.55] | 39.62 | 897.1 [895.7–897.2] |
| the same, BM 64 at 3 stages, still one block | 3 | 8.67 | 12.41 | 20.38 [20.30–20.49] | 42.87 | 991.4 [991.0–991.7] |
| the same, BM 64 at 3 stages, two blocks | 5 | 7.84 | 10.83 | 17.67 [17.39–17.80] | 39.78 | 864.3 [860.1–866.2] |
| **shipped in SHA-1323:** BM by the rule, two blocks, 2 stages at BM 128 | 3 | 7.81 | 10.94 | **17.29** [17.15–17.32] | 39.16 | **854.9** [850.4–858.8] |

- **The second block gives the gain, not the shorter pipeline.** At 4K, going from 4 stages to 3 with one block changes
  the layer by +0.08 ms, and the second block then takes off 0.83 ms. At 16K the second block takes 2.71 ms off the
  BM 64 kernels. "One block" is the same kernel launched with 60,000 B of shared memory asked for, so two cannot fit.
- **BM = 128 is still worth keeping from 256 rows per expert.** It is 9.4 ms faster over the 48 layers at 16K, all of it
  in `gate_up` (7.98 against 8.57 ms; `down` 8.56 against 8.49).
- **32K chunks cost more per token than 16K, in `down`.** It takes 24.9 ms for 32,768 tokens against 8.56 for 16,384, and
  BM = 64 is faster there (23.3). See "Open questions".

In SHA-1314 (measured on spark-5, GB10, driver 580.178.04, CUDA 13.0.88, 2026-12-24, vLLM lane resident and idle; its
counters in probes:SHA-1314-prefill-ncu/README.md; patches over `0aec3f1`;
SHA-1323 built on v2 and v6; runs probes:runs/2026-12-24-SHA-1314-variant-*, `verify --bench --moe-routes`, ms at 16K):

| variant | runs | `gate_up` | `down` | layer | layer at 4K |
|---|---|---|---|---|---|
| shipped | 4 | 9.24–9.39 | 11.43–11.70 | **21.24** | 9.07 |
| v1: `down` reads its token indices once, before the first atomic | 1 | 9.35 | 10.24 | 19.88 | 8.82 |
| v2: v1, and `red.relaxed.gpu.global.add.noftz.bf16x2` in place of `atomicAdd` | 2 | 9.23–9.36 | 8.59–8.61 | 18.38 | 8.52 |
| v5: v2, and two `down` blocks per SM (BM 128, 2 stages) | 1 | 9.29 | 8.75 | 18.28 | 8.31 |
| v6: v2, and two blocks per SM in both kernels (BM 64, 3 stages, `__launch_bounds__(256, 2)`) | 3 | 8.65–8.77 | 8.47–8.61 | **17.59** | 7.93 |

- **v6 took 3.65 ms (17%) off the 16K layer and 1.14 ms (13%) off the 4K layer**, with every grouped
  `verify` row passing. SHA-1323 measured the same design at 0.186 s off the 48 layers, against 0.18 s predicted here.
- 3.0 of the 3.65 ms come from v2, a few lines in `mp_down`. Plain stores in place of the adds (wrong results, a bound)
  give 7.63 ms, so v2 leaves about 1 ms in the adds.
- **The two-block step always changed something else too,** so its gain belongs to the combination. At 4K, where BM stays
  64, going from one block and 4 stages to two blocks and 3 stages takes `gate_up` from 4.85–4.93 to 4.48–4.53 ms (v6) and
  `down` from 3.65–3.78 to 3.35 ms (v5, one run; v6 3.33–3.43). At 16K BM also drops from 128 to 64: `gate_up` gains
  about 0.6 ms and `down` nothing beyond the spread. SHA-1323's one-block, 3-stage run separates the
  two: the gain is the second block's.

In sparkforge (SHA-759, measured on spark-5 as in "Current best", runs under probes:runs/2026-12-21-SHA-759-*; each
variant a patch over the generator, timed by the same `verify --bench --moe-routes`; probes:SHA-759-moe-prefill-routes
README has the patches and scripts):

- **BM, 64 or 128** (layer ms, BM 64 / BM 128): 2,048 tokens 7.09–7.11 / 7.30; 4,096 9.28–9.42 / 9.40 (a tie within
  the about 1.5% run-to-run spread); 16,384 25.63 / 24.42–24.49. The plan's rule, BM = 128 from 256 rows per expert
  (40, 80 and 320 rows at these sizes), picks the faster or tied tile at all three. At 16K BM 128 wins on `gate_up`
  (9.20 against 10.53 ms) and loses slightly on `down` (14.37 against 14.17 ms), so a per-kernel BM is worth at most
  about 0.2 ms.
- **The `down` combine** (`down` ms at 16K; layer ms in brackets): f32 atomics with M-tiles in expert order (all 20 N
  tiles a launch) 23.46 [34.06]; f32 in N-group order, G = 1 (the first plan) 14.21 [24.36]; f32 at G = 2, a 16 MiB
  slice over half the L2, 16.10 [26.19]; f32 with one `float2` atomic per column pair 13.09 [23.07]; BF16 `bf16x2`
  atomics at G = 2 11.36 [21.08]. BF16 was chosen. Its worst error is 1.1e-2 of the 1/64 tolerance at 4K (f32: 2.5e-7).
  The `float2` atomics match BF16 at 2K and 4K; only at 16K, where a 2-byte slice fits twice the columns in L2,
  does BF16 pull ahead. If SHA-773's golden check finds BF16 accumulation too coarse, the `float2` f32 variant costs
  2.0 ms a layer at 16K.
- **`gate_up`'s epilogue in registers:** not possible as first designed. A 16-value requantization block spans two
  warps' columns, so the epilogue stages the scaled gate and up values in shared memory (BM × 132 f32), which sets a
  floor on the kernel's shared memory (design.md D4 of the OpenSpec change). SHA-1323 halved it: the up warps overwrite
  the gate values in place, BM × 68 f32.

In vLLM's b12x prefill MoE on this GB10 (lab:REPORT.md §13.11, measured): deeper pipelines
(2 → 4 stages, 54,272 → 97,280 B of shared memory) and a no-barrier variant gave no gain, and a 128 × 128 tile override
made real-text prefill slower (5.43 → 5.77 s). Its limit at 4,096-token chunks is DRAM, not the pipeline.

## Published, not yet tried on GB10

Searched 2025-01-01 to 2026-12-20 (SHA-759 planning check), then to 2026-12-24 (SHA-1314), 2026-12-25 (SHA-1323) and, for
MXFP8, 2026-12-26 (SHA-776, SHA-1352), for sm_120 and sm_121 block-scaled FP4 GEMMs and grouped MoE GEMMs. Every row is published, not yet tried on GB10; numbers are the authors', on the GPU named.

| technique | source, license, date | reported result | what it would test here |
|---|---|---|---|
| Prefill W4A4 MoE as two warp-specialized Gluon GEMMs on `mma.sync kind::mxf4nvf4`: `gate_up` applies SiLU·mul and requantizes to NVFP4 in its epilogue; `down` applies the routing weight and sums the top k with BF16 atomics (order varies run to run). Static `input_scale`, one per GEMM input: the max over the layer's experts. W4A4 only from 4 rows per expert, W4A16 below | FreeToken PR #736 (`kernel/gluon/nvfp4/moe/sm120_w4a4.py`), Apache-2.0, merged 2026-10-19 | RTX PRO 6000: 1.25× geomean over its previous path for T = 16–4,096, 2.54× at ≥ 128 rows per expert; 1.63× over FlashInfer b12x W4A4 at T = 8,192 (Qwen3.6-35B-A3B layer 1,965 → 677 µs). RTX 5090: 1.57× over b12x at 8,192. No GB10 number | The closest published design to SHA-759: the fused epilogues (no BF16 intermediate, no separate combine) and quantizing activations once with a layer-wide scale. The atomics make output order-dependent; see open questions |
| Persistent grouped GEMM: one launch schedules all experts' dynamic M (shared N and K, M from `seqlens`), 128 × 128 × 128 tile, 3-stage TMA pipeline, 384-thread producer/consumer warp specialization; split-K dispatch for M = 128 and 256 | xinyang-zhou/sm120_nvfp4_ops, MIT, README dated 2026-09-27 | RTX 5090, dense: 1,208 TFLOPS at 512 × 4,096 × 8,192, 105.5% of cuBLASLt; split-K 2.01× at M = 128. No grouped numbers; the README calls its numbers not yet traceable | The persistent dynamic-M scheduler. The tile was sized for a 5090; re-derive for 48 SMs |
| Dense NVFP4 GEMM tuned step by step: 128 × 128 × 128 tile, 8 MMA warps + 1 TMA warp with `setmaxnreg`, 4 stages (2 at 192 × 128), threadblock swizzle, static persistent scheduler | Colfax Research, "Optimizing an NVFP4 Blockscaled GEMM on RTX PRO 6000 Blackwell GPU (SM120)", 2026-08-09; no license stated (ideas only) | RTX PRO 6000: 1,666 TFLOPS, 83% of its clock-adjusted peak at 16K³; swizzling was the largest step (+387 TFLOPS at 32K) | Tile and warp layout for the dense shapes, and how much the tile order is worth at 48 SMs |
| Fused small-row NVFP4 MoE (1–16 routed tokens: quantize, FC1, SiLU·mul with group-16 requantization, grouped FC2, finalize) in one cooperative JIT launch on `mma.sync kind::mxf4nvf4` | SGLang PR #36787 (Qwen3.8 Flash Next on sm120), Apache-2.0, opened 2026-08-28, still open | RTX PRO 6000, Flash Next layer 0: 1 token 72.1 → 45.1 µs, 16 tokens 216.1 → 195.1 µs against FlashInfer CUTLASS. The kernel refuses sm_121 and falls back to CUTLASS; above 16 tokens prefill stays on CUTLASS | Decode and MTP verify, not prefill ([gemv-m2-5.md](gemv-m2-5.md)); listed because it is Flash Next on SM12x |
| Projection with its followers in the epilogue: one launch does the q, k, v GEMM, RMSNorm and RoPE on q and k, and the FP8 cast, reading three separate weight matrices. At low K, where the epilogue outlasts the multiplies, it prefetches the RoPE table during the K loop | [Narrow Kernels](https://bfl.ai/research/narrow-kernels), Black Forest Labs, 2026-12-23, read 2026-12-24; a blog post, ideas only | B200, 9,272 rows, one call under Nsight Compute: PyTorch eager 41 launches, 18.99 GB of DRAM traffic, tensor pipe active 21%; torch.compile 5 launches, 3.18 GB, 64%; fused 1 launch, 3.27 GB, 91%. So against a compiled baseline the gain there was a busier tensor pipe, not less traffic. RoPE prefetch: up to 25% off the kernel time at low K | Whether `qsa_in_proj` should do q/k norm, RoPE and the FP8 K/V cast itself at prefill; see open questions. The post's reason does not carry over as written: its epilogue hides under asynchronous multiplies, and `mma.sync` has no such overlap within a warp |
| One GEMM along K₁ + K₂: two products with the same output shape add into one FP32 accumulator and are rounded once. Between the two K ranges only the `mma` instruction and the pointers change, so the formats can differ (FP8 or NVFP4 base, BF16 second term) | [Narrow Kernels](https://bfl.ai/research/narrow-kernels), Black Forest Labs, 2026-12-23, read 2026-12-24; a blog post, ideas only. It credits FlashInfer for the technique | B200: a rank-r LoRA term costs 5.0% over the plain FP8 GEMM where arithmetic predicts 4.2% | Any pair of projections whose outputs are summed row for row. In a prefill MoE layer the routed rows are sorted by expert and the shared expert's are in token order, so those two do not line up (unverified inference from the grouped layout above) |
| CUTLASS grouped block-scaled FP4 GEMM on SM120 | FlashInfer issue #2723, closed 2026-03-14 by FlashInfer PR #2725 | With CUTLASS 4.2.1 and 4.4.1, every native FP4 MoE backend gave garbage or crashed on SM120 while dense FP4 GEMM worked; the reporter tied it to `compute_120a` versus `compute_120f` | Not a design. A reason to check any CUTLASS-derived grouped FP4 bar for correctness on GB10 before quoting its time |
| Grouped W4A4 GEMM sized so that two blocks fit on an SM: 256 threads, BM 64 or 128, 2 `cp.async` stages, `__launch_bounds__(256, 2)`. Optionally one block runs several N tiles in a row through one pipeline, so a short-K `down` pays its prologue once | HawkBearPig/dgpp PR #50 (`src/kernels/moe_w4a4.cu`), Apache-2.0, merged 2026-09-25, read 2026-12-24 | GB10, the authors' own: 8,192 tokens × top 10 over 256 experts, gate/up 3.27 ms W4A4 against 5.28 ms W4A16; time to first token 5.4–6.3% lower on two GB10s with Flash Next | The two-block half is shipped (SHA-1323). The N-tile chaining is untried: v6's `down` still spent 29% of its samples in the prologue |
| Grouped W4A4 prefill MoE with two blocks per SM: BM 128 or 64, 2 or 3 stages, `__launch_bounds__(256, 2)`, and `red` adds in `down` | [ZenCompute/ZenMoE](https://github.com/ZenCompute/ZenMoE), Apache-2.0, `ac33ba984`, 2026-12-17, read 2026-12-25 | RTX 5090, the authors' own: one layer at 8,192 tokens 597.4 µs. No GB10 number | Nothing new: SHA-1323 reached the same shape from GB10's own limits, with no code taken |
| `gate_up` epilogue where the up warps hand their sums to the gate warps through shared memory | [zephel01/abyss](https://github.com/zephel01/abyss) `src/prefill/moe_fp4.cuh`, MIT, `f7eaf9d9`, 2026-11-23, read 2026-12-25; sm_120 only | no number copied | The same halving of the epilogue's buffer as SHA-1323's, in the other direction; shipped here, with no code taken |
| Tried in SHA-1588, shipped at BM 128 ("Tried"): grouped W4A4 MoE with one 512-thread block per SM over 64 rows × 256 weight columns | [niko1221/strata](https://github.com/niko1221/strata) `engine/src/prefill/moe_fp4_tc.cu`, MIT, `464a7bde`, 2026-12-25, read the same day; builds for sm_120 and sm_121 | no number copied | One wide block against two narrow ones: whether sharing one expert's token rows over 256 columns lowers `gate_up`'s load cost |
| 128-token blocks for short dense NVFP4 chunks on sm_121 | jesdga95/basalt PR #4117, MIT, opened 2026-12-22, still open | see the PR; no number copied | Tile height for short chunks, not 16K |
| Slicing the HyperConnection prefill into 256–320-token pieces that stay in L2, with 64 × 64 TMA tiles for medium widths | jesdga95/basalt PR #4022, MIT, opened 2026-12-22, still open | GB10, the authors' own: 16,384-token prefill 1.37% faster | Keeping an intermediate in L2 instead of DRAM, the idea `down`'s 59 MB intermediate would need |
| cuDNN in place of b12x for dense MXFP8 above M = 1,024 on SM12x | FlashInfer PR #11292, Apache-2.0, open, read 2026-12-26 | 1.07–1.22× | Agrees with the table above: cuDNN is the bar at M = 4,096 on three of the four shapes |
| MXFP8 tile groups sized to L2 | FlashInfer PR #11140, Apache-2.0, open, read 2026-12-26 (part of its text only) | not copied | What `group_n` already does here; its group rule against ours (half of L2) |
| Shared-expert gate·up with the activation in the GEMM's epilogue | CentML/vllm PR 64, found 2026-12-28; only a search summary was seen (the page did not load), so its license, hardware and numbers are unknown | none seen | Nothing new: SHA-1429 reached the same shape from its own prototype, with no code taken |
| One SwiGLU GEMM that reads gate and up as pairs of 32 columns | cuDNN `gemm_swiglu` documentation (NVIDIA), read 2026-12-28; for SM100 and later datacenter parts, documentation only | none quoted for GB10 | Nothing as written: it pairs columns inside one interleaved weight, and the checkpoint keeps gate and up as two halves. `gemm_shared_act` loads a 64-row box of each instead |
| MXFP8 GEMM walking N in windows, with TMA loads | jesdga95/basalt PRs #4610 and #4647, MIT, open, read 2026-12-26 | TMA faster than 16-byte copies | Nothing new: SHA-776 measured the same and ships TMA loads |

Rejected: nothing found needs `wgmma`, `tcgen05` or TMEM; the TMA-based designs (Colfax, sm120_nvfp4_ops) use TMA
without multicast, which GB10 has. Except where a row names GB10 or sm_121, they were tuned on 170–188-SM parts with
about 1.8 TB/s, so their tiles and wave counts are starting points to re-derive.

## Open questions

- **Closed (SHA-759): combine with atomics, or in a fixed order?** Production uses BF16 atomics in N-group order;
  `verify` uses an ordered path (f32 rows summed in slot order, one BF16 rounding) that repeats bitwise. Timings under
  "Tried". The finishing order is why repeated prompts differ (measured in SHA-1477: with atomics 81 of 81 repeats differ on the small
  random model and 27 of 27 on the checkpoint, with the ordered path none; probes:SHA-1477-fixed-order-down). The ordered path takes 21.13 ms a layer at 16K
  against 7.83 (measured: probes:runs/2026-12-31-SHA-1477-down-1 to -3, medians). `generate --repeatable` runs it (SHA-1546): a cold 16K
  prompt takes 3.27 s in place of 2.63, 30 of 30 checkpoint answers repeat against 16 of 30, and on 120 long questions it was right on 91
  and the atomics on 89 (measured at `0f44e72`: probes:SHA-1546-repeatable).
- **Can `down` repeat exactly at close to the atomic path's time?** Integer adds give the same sum in any order, so atomics on a
  fixed-point accumulator would repeat (unverified, not tried on GB10). Open: a scale that neither overflows nor loses precision,
  and the L2 traffic of 4-byte elements. Decision experiment: `down` with `red.add.s32` into a `[T][H]` accumulator and one pass to
  round it to BF16, timed with `verify --bench` on the 16K routes; it is only worth building if a fixed order is wanted.
- **Closed (SHA-759, again in SHA-1323): BM = 64 or 128?** The 256-rows-per-expert threshold holds on replayed routes,
  with one block per SM and with two; timings under "Tried".
- **Closed (SHA-1314): why is the grouped layer 4.5× its weight floor at 16K?** `down` re-reads a token index before every
  atomic, `gate_up` is held up by its loads, and only one block fits on an SM. Counters in
  probes:SHA-1314-prefill-ncu/README.md, the fix (SHA-1323) under "Tried". The layer was then 3.8× its floor; the
  shipped kernels' counters (SHA-1588) are under "Where the 16K layer's time goes".
- **Why does `down` cost 2.9 times as much for twice the tokens at 32K?** (Measured before SHA-1455; not timed since.) It
  launches one N group at a time, sized so the accumulator slice stays in half the L2 (a third since SHA-1455), so at 32K it makes twice the launches and each reads the whole intermediate,
  now 118 MB (code, and arithmetic; that this is the cause is unverified). Decision experiment, only if 32K chunks are
  planned: time `down` at 32K with 1, 2 and 4 N tiles a group, and read `lts__d_sectors_fill_sysmem.sum` for one launch
  of each.
- **How much of `gate_up`'s load cost can go?** Partly answered (SHA-1455, "Tried"): at 16K the weight loads are worth at
  most 2.0 ms and the row loads 1.7, of 7.9. A warp that copies weights in bulk, and L2 prefetches, did not recover the
  weight half. One 512-thread block over 256 columns (strata's shape) shipped in SHA-1588 at BM 128: 0.3 ms off `gate_up` at
  16K, nothing at 4K ("Tried"). Its samples now stall on the tensor pipe (20.7%) and the copy queue (15.5%) with the pipe 36%
  busy; what would lower those is open. Decision experiment: ncu on the shipped kernel with the epilogue's quantize moved to a
  second pass, to see whether its 14% of samples is the next cost.
- **Closed (SHA-1455): does chaining N tiles in one block help `down`?** Not at 16K by itself. A block that also keeps its
  rows' activations in shared memory does; timings under "Tried".
- **What does the 70% kernel on `out` look like?** (Still open after SHA-1352, whose kernel is at 66% there at M = 4,096 and 70% at 16,384.) FlashInfer's cuDNN backend reaches 70–71% of peak on `out` at
  M = 4,096 in both formats, and b12x is 1.9× slower than cuDNN on MXFP8 `out` at that M while it wins at M ≤ 128.
  Decision experiment (SHA-759, SHA-776): under Nsight Compute on spark-5, as root, capture the best backend's kernel
  for `out` at M = 4,096 in each format (tile shape, CTAs per SM, registers, issued `mma` shape, shared-memory stages),
  and write them into this page before choosing sparkforge's tile. If the best kernel issues the same `m16n8k64` and
  `m16n8k32` instructions the peaks use, the 70% is reachable with `mma.sync` and the design question is the tile.
- **Is the `down` shape (K = 640) limited by DRAM or by the kernel?** It is at 33–51% of peak, the lowest of the four.
  Decision experiment (SHA-759, SHA-776): under Nsight Compute on spark-5, as root, capture FlashInfer's `down` kernel at
  M = 4,096 in each format and read `lts__d_sectors_fill_sysmem.sum` and
  `lts__t_sectors_aperture_sysmem_op_write.sum` (each × 32 B: DRAM bytes read and written),
  `gpu__time_duration.sum` and the
  tensor-pipe utilisation for the same launch, and write the numbers on this page. The ticket then decides whether the
  60% target applies to this shape. Until then, report a sparkforge `down` result as two numbers: its ratio to a FlashInfer
  run in the same session and its percent of peak.
- **Closed (SHA-1429): how much of the shared expert's stage can fusing save?** 70.5 ms of 154.5 over 48 layers at 16,384 tokens,
  92% of the 77 ms the issue allowed for at most. In the prototype `silu_mul`, the second quantizer and the gated write took
  1.39 ms a layer alone (measured: probes:SHA-1429-shared-expert-folds). What went away is their traffic: SiLU and the second quantizer now run in the gate·up
  GEMM's epilogue, the gate is applied in down's, and x is read once for its quantizer and its gate. The stage is still 2.7 times its GEMMs'
  compute floor of 0.65 ms (arithmetic).
- **Closed (SHA-1457): do the activation quantizers fold into the kernels before them?** Yes, all four, and with the same bytes; the times are under "sparkforge
  MXFP8". For the MoE layer's x there were two ways: one quantizer that writes both formats saved 352 µs a layer [287–450], and writing the NVFP4
  rows in the mixer's `hc_prefill_up` 310 µs [296–333], with 8 bytes of spill a thread (measured: probes:SHA-1457-quantizer-folds/summary.txt).
  The ranges overlap. The first was built, because it leaves the mixer alone.
- **Why is cuDNN faster on `out` (2,560 × 6,144)?** At M = 16,384 cuDNN 9.20 takes 2,821 µs (183 TFLOPS, 73%) and `gemm_gdn_out_proj` and `gemm_qsa_o_proj`
  3,016 and 3,010 (171, 69%) in the same session, so cuDNN takes 6% less; FlashInfer's cutlass backend takes 5,236 (measured:
  probes:SHA-1457-quantizer-folds/cudnn/results.json, FlashInfer 0.7.7, 30 iterations, and probes:runs/2026-12-31-SHA-1457-out-sparkforge). Each
  harness empties L2 in its own way. The name of cuDNN's kernel contains `128x128x128` (measured, same file); if that is its tile (unverified), it takes 128
  values of K a step and ours 64. A 16K prompt launches the two 48 times (36 and 12), so 6% is about 9 ms of it (arithmetic).
  Decision experiment: an Nsight Compute capture of cuDNN's kernel beside `gemm_gdn_out_proj` for blocks per SM, registers, shared memory and
  DRAM bytes, then our template with a 128-value K step at this shape. The harness needs the vLLM lane stopped.
- **Should `qsa_in_proj` run q/k norm, RoPE and the FP8 K/V cast in its epilogue at prefill?** As a separate kernel,
  that step reads q, k and v in BF16 (7,168 of the 13,952 output columns) and writes q in BF16 and K/V in FP8. At
  M = 4,096 that is 59 MB read and 55 MB written, about 0.43 ms at 262.6 GB/s if none of it stays in L2, against a
  1.18 ms MXFP8 compute floor for the GEMM (unverified arithmetic; at decode the same step is
  `qsa_qk_norm_rope_kv_append`). Fusing it needs a head's 256 columns in one CTA for the norm, and `mma.sync` gives no
  free time to hide it in, so the saving is the traffic less the epilogue's instructions. The post's own compiled
  baseline moved no more DRAM bytes than its fused kernel, so the traffic saving may not appear if L2 holds the
  intermediates; at M = 4,096 they are 59 MB against GB10's 24 MiB. Decision experiment (the plain GEMM is built, SHA-776): add the epilogue, and time plain + separate kernel against fused at
  M = 1,024 and 4,096 in one session, reading DRAM bytes for each under Nsight Compute. Compare the outputs
  first: the fused kernel skips the BF16 rounding between the GEMM and the norm, so its q, K and V need not match the
  separate kernel's bits. Both must be within `verify`'s tolerance of the f64 reference, with the fused error no larger
  than the separate one's. Then fuse if the separate pair is slower by more than the session's noise.
- **Closed (SHA-776) for BF16 output: does an FP8 `mma.sync` GEMM lose accuracy as K grows?** `verify`'s worst error is
  3.79e-3 at K = 640, 2,560 and 6,144 (M = 16,384), which is BF16 output rounding; growth below that rounding would not show. The post found two FP8 routes on Hopper whose error
  against an FP64 reference grew with K, and fixed them by promoting the accumulators at a cost of 5% of kernel time
  (published, 2026-12-23, H200).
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
