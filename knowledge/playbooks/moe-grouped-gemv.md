<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# Playbook: MoE decode layer and grouped expert GEMVs

Last checked: 2027-01-02 (no new search of published work), reconciled with sparkforge `HEAD` (`7b36968`): decode
(`SHA-804` PR #218 16-set bench and decode limit, `SHA-1466` PR #244 PDL ordinary loads, `SHA-1432` PR #235 M = 2..8
verify-width MoE, open tickets `SHA-1427` and `SHA-976`) and the MoE layer at prefill (`SHA-777`, routed experts
`SHA-1323`, `SHA-1455` PR #232, `SHA-1316` PR #260, `SHA-1588` PR #267, fixed-order combine `SHA-1477`/`SHA-1546` PRs
#256 and #261, shared expert on MXFP8 `SHA-1349`, folded into three kernels `SHA-1429`, and merged quantizer `SHA-1457`
PR #254). Earlier checkpoints: 2026-12-29 for M = 2..8 (SHA-1432, sparkforge `48e8646`); 2026-12-28 (decode: sparkforge
`b94d7bf`, SHA-804). Published work looked up 2026-12-02, again for FlashInfer v0.7.7 in
SHA-1194, for PDL prefetch and memory visibility in SHA-995's planning check, for router GEMV and top-k kernels on
sm_120/sm_121 from 2025-01-01 to 2026-12-12 in SHA-942's planning check, and for MoE prefill routing from 2026-12-12 to
2026-12-24 in SHA-777's; 2026-12-24, SHA-1318: one post, not a new search; MoE decode kernels from 2026-12-02 to
2026-12-28 in SHA-804's, where FlashInfer #10375, #10427, #10980 and #11054 and vLLM #66917 and #68082 were listed but not
read. Labels and source names are defined in
[../README.md](../README.md); hardware numbers are in
[../gb10.md](../gb10.md); routing statistics are in [../moe-routing-flash-next.md](../moe-routing-flash-next.md).

**Scope:** one decode token through an MoE layer: the router GEMV and top-k (`moe_router`), the grouped routed-expert
GEMVs, the shared expert, SiLU and the weighted combine. Kernels: `moe_mixed_gate_up` and `moe_mixed_down` (Flash
Next, fusion F9), `moe_gate_up` and `moe_down` (Qwen3-30B-A3B, BF16), and the grouped NVFP4 `gemv_expert_gate_up` /
`gemv_expert_down` of the composed fallback path. The whole MoE layer at prefill (router GEMM, top-k, device route
table, shared expert and the grouped routed experts, SHA-777) is in its own section below; the grouped routed GEMMs'
kernel detail is in [prefill-gemm.md](prefill-gemm.md).

## The limit

The layer's bytes are fixed by the routing and formats: the router's weights, the top-k experts' weights and the shared
expert's (reducing the router's 2.6 MB BF16 weights to MXFP8 is tracked as open ticket **SHA-976**, `Soon`).
For Flash Next (512 experts, top 10, NVFP4 routed experts, an MXFP8 shared expert of the same width, hidden 2,560) a
layer reads 35.3 MB: about 2.6 MB of router weights and 32.7 MB of experts (gate/up 21.8 MB, down 10.9 MB) (code:
the planner's byte counts, PR #39). At 262.6 GB/s the experts would take 124.5 µs, but that peak is one contiguous pass over
1 GiB and ten scattered experts do not reach it. Kernels that only load the layer's 35.3 MB, with no math and no waiting on the
router, take 147–151 µs in the best block orders tried (234–240 GB/s) and 167 µs when neighbouring blocks read the same expert
(measured: probes:SHA-804-moe-decode/README.md). Use that range, not 262.6 GB/s, to size work on this layer: against
the chained layer's 159 µs, the remaining gap is 8–12 µs per layer, at most 0.4–0.6 ms per step (unverified inference
from SHA-804's measurements; open ticket **SHA-1427**). The router's top-k must finish before any routed weight address
is known; since SHA-995 (PR #126), `moe_mixed_gate_up` prefetches the shared expert's rows before its wait and
`moe_mixed_down` prefetches both its shared rows and its routed tiles after `ids` are released (code: `MOE_MIXED` in
`src/codegen.rs`), though only 18 of 81 shared gate/up CTAs (~0.38 MB) enter before the router's `ids` arrive (measured:
SHA-942 E5, probes:SHA-942-moe-router/README.md).

Across a step, the three MoE kernels move 1,696 MB of Flash Next's 7,337 MB (6,861 MB total step bytes since SHA-916's
default 12-bit storage, PRs #151, #153, #157) and took 8.35 ms at `b5efc54` against a 6.46 ms floor
at 262.6 GB/s: **1.88 ms per step over the 262.6 GB/s floor**, and `moe_mixed_gate_up` alone, 0.99 ms over, was the largest
single-kernel gap in the step (the five dense GEMVs of [gemv-m1.md](gemv-m1.md) summed to about 2.4 ms) (measured:
probes:SHA-916-decode-byte-budget/budget-sha915-4096.md, recomputed at 262.6 GB/s).

## Current best on GB10

Isolated numbers are `verify --bench` at main `835712a` with weights rotated over expert sets, unless a row says otherwise
(measured: probes:runs/2026-12-01-SHA-baseline-main-835712a-*). Graph numbers are the node-level trace at position
4096, sparkforge `b5efc54` (measured: probes:runs/2026-12-01-SHA-915-nsys-node-4096, with
probes:SHA-916-decode-byte-budget/budget-sha915-4096.md). Percentages are of 262.6 GB/s.

**Stale since SHA-1341 (2026-12-25):** the isolated column. The routers read 7–8% too fast, the MoE layers 1–3%, and the grouped
NVFP4 experts within about 1%. New times: Flash Next `moe_router` 20.4 µs (its kernel also changed, in SHA-942) and MoE
layer 146.1 µs; Qwen3-30B-A3B `moe_router` 8.2 µs and MoE layer 327.8 µs. Every row:
[../bench-timing.md](../bench-timing.md).

**Stale since SHA-804 (2026-12-28):** every isolated and PDL-chained Flash Next MoE layer time taken before it, here and in "Tried". They
used 3 expert sets, which partly stay in L2, and read about 12% (isolated) and 15% (chained) low. Over 16 sets the same kernels
take 167.0–167.3 µs isolated and 162.1–165.6 µs chained, against 145.0–148.0 and 136.3–142.6 µs over 3 sets the same day. The chained
time agrees with 159 µs in a separate chain and 165–167 µs in the real engine on a four-layer checkpoint. Qwen3-30B-A3B's
layer is unchanged: 323.3 µs over 16 sets, 329.2 over 1, one run each (measured: probes:runs/2026-12-28-SHA-804-*,
probes:SHA-804-moe-decode/README.md).

| kernel | what it reads per launch | isolated | in graph, per step (48 layers) | How known |
|---|---|---|---|---|
| Flash Next `moe_router` (BF16 512 × 2,560, top 10) | 2.6 MB | 16.6–16.9 µs on random weights after SHA-1432 (PR #235) fixed `verify`'s zero-weight all-tie bench; stale all-tie readings: 20.4 µs (SHA-1341 + SHA-942 E6) and 16.3 µs, 161 GB/s (61%, `835712a`) | 0.82 ms, 154 GB/s (59%), 0.34 ms over floor at `b5efc54`, before the router had a PDL wait (stale). With SHA-995 (`3ff6e2c`): 0.937 ms charged, 19.5 µs per launch, about 134 GB/s (51%), 0.46 ms over floor. With SHA-942's E6 top-k (`1b8bb22` plus E6, against `1b8bb22` in the same lane stop): 0.852 ms charged (0.942 ms base), 17.8 µs per launch, about 148 GB/s (56%), 0.37 ms over floor | measured; random-weight isolated: probes:SHA-1432-verify-width/results/spark-5-2026-12-29/pairs-*.txt; second graph number: probes:SHA-995-moe-down-prefetch/window-rank-base-vs-prefetch.txt; third: probes:SHA-942-moe-router/window-rank-e6-vs-main.txt |
| Flash Next `moe_mixed_gate_up` (10 routed NVFP4 + shared MXFP8 gate/up, SiLU, shared gate) | 21.9 MB (Nsight Compute; planner 21.8) | in the layer row | 4.98 ms, 210 GB/s (80%), 0.99 ms over floor | measured |
| Flash Next `moe_mixed_down` (routed + shared down, weighted combine) | 11.0 MB (Nsight Compute; planner 10.9) | in the layer row | 2.55 ms, 206 GB/s (78%), 0.55 ms over floor | measured |
| Flash Next MoE layer, 3 launches | 35.3 MB | 167.0–167.3 µs, 211–212 GB/s (81%), over 16 sets (SHA-804, PR #218); with SHA-1466's ordinary loads (PR #244, 40-process mean): 168.4 µs against 167.7 before; stale (3 sets): 150.9 µs, and 144.6–147.2 µs in PRs #51 and #54 | 8.35 ms, 203 GB/s (77%) | measured: probes:runs/2026-12-28-SHA-804-*, probes:SHA-1466-pdl-step-inputs/README.md |
| Flash Next MoE layer, PDL-chained graph of router, gate/up and down (`verify`'s `moe layer pdl` row) | 35.3 MB, the same three launches as the row above (the router's 2.6 MB included) | 162.1–165.6 µs per layer, 213–218 GB/s (81–83%), over 16 sets (SHA-804, PR #218); with SHA-1466's ordinary loads (PR #244, 40-process mean): 159.7 µs against 157.9 before (individual processes land near 155 or 166 µs on both builds); stale (3 sets): 133.8–141.8 µs per layer with SHA-995's prefetch, against 139.2–146.2 µs without it, 6 alternating rounds | not traced | measured: probes:runs/2026-12-28-SHA-804-*, probes:SHA-1466-pdl-step-inputs/README.md, probes:SHA-995-moe-down-prefetch/README.md (A/B 2) |
| Flash Next verify-width MoE (`moe_mixed_gate_up_m<M>` + `moe_mixed_down_m<M>`, recorded routes, SHA-1432 PR #235) | grows with distinct experts U (`U = 33` at M = 5, `U = 53` at M = 8) + 5.1 MB shared | M = 2: 215.5 µs (from 219.7; 218.6 from 222.8 in 8 later pairs); M = 3: 282.5 (from 291.4); M = 4: 360.1 (from 373.9); M = 5: **396.0 µs** (from 424.2, 243 GB/s); M = 8: **708.8 µs** (from 739.8, 214 GB/s) | in chained 48-layer pass without attention at M = 5: gate/up −0.83 ms, down −0.28 ms | measured: probes:runs/2026-12-29-SHA-1432-r*, probes:runs/2026-12-30-SHA-1432-r* (excluding `r10`), probes:SHA-1432-verify-width/results/spark-5-2026-12-29/ |
| Flash Next verify-width router (`moe_router_m<M>`, random weights, SHA-1432 PR #235) | 2.6 MB | M = 2: 18.9 µs (from 18.6); M = 5: **20.8 µs** (from 23.8); M = 8: **25.0 µs** (from 32.8) | in chained pass at M = 5: −0.10 ms | measured: same SHA-1432 runs |
| Qwen3-30B-A3B MoE layer (BF16, 128 experts, top 8, no shared expert), 3 launches | 76.0 MB per expert set | 322–335 µs, 227–236 GB/s (86–90%) | not traced | measured: baseline run, `docs/kernels.md` Part 4 |
| Qwen3-30B-A3B `moe_router` (128 × 2,048, top 8) | 0.5 MB | 7.9 µs, 66 GB/s | not traced | measured: baseline run |
| Grouped NVFP4 `gemv_expert_gate_up`, Flash Next, 10 experts | 18.4 MB | 82.8 µs, 223 GB/s (85%) | composed path only | measured: baseline run |
| Grouped NVFP4 `gemv_expert_down`, Flash Next, 10 experts | 9.2 MB | 43.4 µs, 212 GB/s (81%) | composed path only | measured: baseline run |
| Grouped NVFP4 `gemv_expert_gate_up`, Qwen3-30B-A3B, 8 experts | 14.2 MB | 58.9 µs, 240–241 GB/s (92%) | – | measured: `docs/kernels.md` Part 4 (2026-11-25) |

The F9 launch geometry in that run: gate/up 125 routed + 81 shared CTAs with 10 K splits; down 150 routed + 320 shared
CTAs with 3 K splits, 8 warps each (measured: baseline run output; code: `plan_moe_mixed` in `src/plan.rs`).

### MoE layer at prefill, Flash Next (SHA-777, routed experts SHA-1323 / SHA-1455 / SHA-1588, shared expert SHA-1349 / SHA-1429 / SHA-1457)

Latest 48-layer breakdown at 16,384 tokens (measured: `verify --bench --moe-routes` on spark-5, GB10, driver 580.178.04,
CUDA 13.0.88, 2026-12-31, `gpu_shared: no` and `cpu_shared: no`, medians of 3 alternating runs at `c3390aa` against
`main` `7fc8566`, probes:runs/2026-12-31-SHA-1457-r1-*, `-r2-*` and `-r3-*`, probes:SHA-1457-quantizer-folds/pairs.txt),
beside SHA-1429's earlier series (medians of 3 alternating runs against `b68af51`, probes:runs/2026-12-29-SHA-1429-r5-*,
`-r6-*` and `-r8-*`). Each of the 48 layers' real routes is replayed (the 14,568-token prompt, its first 1,816 tokens
repeated); random experts, shared expert, router and gate; the router, top-k and shared expert timed once and charged to
every layer, their weights rotated over copies spanning 3 × L2; the route table and the routed stages timed per layer
from DRAM.

| stage | per 16K prefill (48 layers), SHA-1457 (PR #254) | earlier: SHA-1429 (`main` before SHA-1429) |
|---|---|---|
| routed experts (`gate_up`, `down` with BF16 atomics; `quant_fp4_rows` folded into shared quantizer since SHA-1457) | 799.8 ms (`7fc8566` 823.7) | 853.4 ms (849.7) |
| shared expert (`quant_mx8_fp4_rows_gate`, `gemm_shared_act`, `gemm_shared_down_gated`; quantizer now serves routed too) | 91.3 ms (`7fc8566` 83.5) | 84.0 ms (154.5) |
| router GEMM (`gemm_moe_router`, f32 logits, 0.85 ms) and top-k (0.16 ms) | 48.3 ms (`7fc8566` 48.0) | 48.8 ms (48.6) |
| device route table (`moe_route_count`, `scan`, `scatter`, 0.10 ms) | 4.7 ms (`7fc8566` 4.8) | 4.8 ms (6.9) |
| total | **945.1 ms** (`7fc8566` 960.0) | 990.9 ms (1,061.7) |

Progression over the 48 layers at 16K (measured, same-session alternating runs on spark-5): SHA-1349 moved the shared
expert to MXFP8 (183.5 → 156.9 ms); SHA-1429 folded it from six kernels into three (154.5 → 84.0 ms, −70.5 ms);
SHA-1455 (PR #232) kept 64 rows' activations in shared memory across `down`'s N group (routed experts 863.3 → 833.4 ms,
whole MoE layers 1,000.1 → 969.7 ms; probes:runs/2026-12-30-SHA-1455-tail-*); SHA-1457 (PR #254) merged `quant_fp4_rows`
into `quant_mx8_fp4_rows_gate` (960.0 → 945.1 ms, −15 ms); SHA-1316 (PR #260) hardened grouped checks and rotated the
grouped bench over 2 expert-table copies for ≥ 83 experts (16.09 ms on layer 47 at 16K, probes:runs/2026-12-31-SHA-1316-verify-bench-16k);
and SHA-1588 (PR #267) widened `gate_up` at BM 128 to two gate/up pairs per 512-thread block (`gate_up` 7.86 → 7.54 ms
beside the idle lane over 5 clean pairs, 8.06–8.09 → 7.80–7.86 ms with the lane stopped, and 16–22 ms off a cold 16K
prompt; grouped GEMM detail in [prefill-gemm.md](prefill-gemm.md)).

- **Repeatable prompts (`Combine::Ordered`, SHA-1477 / SHA-1546, PRs #256 and #261).** Repeated prompt chunks differ by
  default because `gemm_moe_down_fp4` adds routed rows into the BF16 accumulator with atomics (`Combine::Atomic`): 27 of
  27 checkpoint repeats differed with atomics and 0 of 27 with `Combine::Ordered` (measured: probes:SHA-1477-fixed-order-down/README.md).
  `generate --repeatable` uses the fixed order at 21.13 against 7.83 ms/layer at 16K (medians of 3 clean runs,
  probes:runs/2026-12-31-SHA-1477-down-*), +0.64 s over a cold 16K prompt (measured: `docs/performance.md` §1).

- **Until SHA-1429 the route-table row showed the CPU's time, and the top-k row could.** Before each launch the engine generated the layer's source again to
  check it against the plan. With the folded kernels in that source, one check took 223 µs of a spark-5 CPU, and the top-k read
  226 µs in runs of the MoE checks alone and 268–277 in full ones, against 153–167 on `main`, though its machine code was the same
  (measured: probes:SHA-1429-shared-expert-folds/placement.txt and runs `r1` to `r4`; machine code compared in nvcc builds). Putting the old buffers
  back did not change it, so buffer placement was not the cause. The engine now remembers a plan that passed: the top-k
  reads 152–180 µs again and the route table about 0.10 ms a layer instead of 0.14. The slower top-k and route table in SHA-1349's `main` runs (0.21 ms and 10.6) are
  probably the same effect (unverified).
- **Against vLLM** (b12x, routed experts only): 1,766 ms on real text (36.8 ms × 48 layers for 14,568 tokens) and
  1,366 ms on a random-token 16K prompt (measured: lab:REPORT.md §13.8, §13.11). The routed sum is 855–866 ms. Neither
  bar is for exactly 16,384 real tokens.
- **The routed time barely depends on the layer.** Touched experts range 436 (layer 47) to 510, and the weight floors
  4.59–5.37 ms, but the routed time stays at 17.1–18.1 ms, 3.3–3.8× its floor. The kernels are not DRAM-bound at 16K;
  SHA-1314 profiled why, and SHA-1323 removed two of the causes (1,050.4 ms before it, in the same session).
- **SHA-777's planning predictions, graded against its own run** (probes:runs/2026-12-24-SHA-777-moe-prefill-layer): routed ≈ 1.0 s (48 × layer 47; measured 1.05 s); router ≈ 0.6 ms at
  70 TFLOPS (measured 0.89 ms, 48 TFLOPS); top-k plus route table ≲ 0.3 ms (measured 0.27 ms); shared expert ≈ 2.1–2.5
  ms a layer (measured 3.78 ms: its two GEMMs take 2.45 ms, `silu_mul` and the gated write the other 1.33 ms, by
  difference); MoE total ≈ 1.15 s (measured 1.29 s).
- Checks in SHA-777's run: the router's f32 logits within 0.001 of their accumulation bound, the top-k equal to
  `moe::route` on the device logits, 97 device route tables bitwise equal to the host's, and the ordered layer within
  2.5e-3 of its f64 reference.
- **Real weights (measured, spark-5, probes `SHA-777-moe-prefill-layer/real-check`, run 4 passes).** On the Flash Next
  checkpoint, layers 0 and 47, 64 random unit-RMS tokens, the prefill picks the same experts as decode on every token.
  W4A4 prefill differs from W4A16 decode by a median 0.09–0.13 of a token's largest MoE output value (largest 0.24):
  that is NVFP4 activation rounding, reproduced in f64 on the host (`w4a4_gap.py`), not a kernel error. vLLM's b12x
  prefill makes the same W4A4 choice; whether it costs end-to-end quality is unmeasured. A check against decode has to
  feed decode the prefill's rounding and stage it: re-rounding decode's BF16 intermediate flips E2M1 codes and E4M3
  scales near thresholds (median 0.011–0.019 in the host model), and the BF16 atomic combine adds 0.006–0.008 (largest
  0.019) on its own. Staged, the intermediate is within 1.04 block steps of decode's and the ordered output within
  7.9e-3; the atomic output is at 0.73 of its bound. The gate/up `input_scale` is one value over the 512 experts in
  both layers; `down`'s varies per expert (249 and 286 distinct values).
- **Real weights with the shared expert on MXFP8 (measured, spark-5, 2026-12-28,
  probes:runs/2026-12-28-SHA-1349-real-check-main and -mxfp8, one session).** Rounding the shared expert's two inputs to
  E4M3 moves the prefill's difference from plain W4A16 decode from a median 0.093 to 0.104 of a token's largest value in
  layer 0 (largest 0.242 to 0.248) and from 0.128 to 0.131 in layer 47 (0.213 to 0.222): 64 random tokens a layer, so this
  says nothing about end-to-end quality. Staged against decode on the same rounded inputs, the ordered output is within
  7.9e-3 in both layers. The shared expert's scale bytes are 111 to 119 in all 48 layers and none of its 235.9M weight
  codes is NaN (probes:SHA-1349-shared-expert-mxfp8/scale_scan.out).
- **Compare W4A4 experts on one shared input, not at the end of a prompt.** Measured on spark-5, 2026-12-28, with a random
  4-layer model whose layers all have experts (probes `SHA-1361-flash-next-prefill/w4a4-reference.log` and `w4a4-inputs.log`).
  On the same input rows, a chunk's MoE output was 0.019 to 0.021 of its rms from decode's kernels fed FP4-rounded inputs (the W4A4
  reference), W4A16 0.10 to 0.11 from that same reference, and both sides picked the same experts for all 256 tokens in all 4 layers. When each side computed its own inputs,
  those differed by a median 17% by layer 3, 181 of the 256 tokens picked at least one other expert there, and the outputs differed
  by a median 0.36.
- **Trained layers agree as well on shared inputs, and whole prompts still cannot tell W4A4 from W4A16.** Measured on spark-5,
  2026-12-28, on the Flash Next checkpoint at sparkforge `f0842da`, before the shared expert moved to MXFP8 (probes
  `SHA-1361-flash-next-prefill/checkpoint/layers.log` and `comparison.log`, prompts of real text). On the same rows each of the 48
  layers was 0.006 to 0.030 of its rms from the W4A4 reference, and W4A16 at least 2.7 times farther from that same reference (chunk
  against W4A16 was not measured directly). At the end of a prompt of
  100 to 4,096 tokens the logits were 0.16 to 0.23 of their rms from the W4A4 reference and 0.15 to 0.21 from W4A16. Cutting the
  same prompt in two moved them by 0.17 to 0.31. Measured again on 2026-12-29 at `3a4e7de` and `68e7b0e`, with the shared expert in
  MXFP8 (probes `checkpoint/layers-main.log`, `layers-full.log`): 0.009 to 0.028 at 100, 1,024 and 16,384 tokens, 0.010 to 0.029 over 64
  one-token chunks, and W4A16 at least 2.3 times farther from the reference.
- **Never judge an MoE layer on one row.** Single rows of right layers reach 0.077 of their rms from the W4A4 reference, against a median of
  0.017, and 3 of 1,024 were over half as far from it as from W4A16, all with the same experts picked (measured: probes
  `SHA-1361-flash-next-prefill/w4a4-inputs.log`). Use at least 64 rows.

## What the measurements say

1. **The bytes are right; the rate is not.** Nsight Compute reads 21.90 MB per `moe_mixed_gate_up` launch and 10.95 MB
   per `moe_mixed_down` launch, what the planner says, with 30.2 of 32 bytes used per DRAM sector (measured:
   probes:SHA-916-decode-byte-budget/ncu-summary-b5efc54.txt, probes:SHA-941-hc-down/README.md, ncu section).
   Fewer bytes per layer would need a different format, not a different kernel (for the BF16 router weights, 2.6 MB per
   layer / 125.8 MB per step, quantizing to MXFP8 is tracked as open ticket **SHA-976**, `Soon`).
2. **Each kernel is latency-bound alone, at about 200 GB/s.** `moe_mixed_down` issues on 17.7% of scheduler cycles
   with 0.23 eligible warps; `long_scoreboard` is the top stall in both (measured: same ncu section).
3. **Occupancy and wave tails.** Gate/up runs at 80 registers, so 3 CTAs per SM and 50% theoretical occupancy, over
   1.43 waves; down at 64 registers (67%) over 2.45 waves, with a `membar` stall of 3.8 cycles per issue (measured:
   probes:SHA-916-decode-byte-budget/ncu-summary-b5efc54.txt). **They are not what limits the layer** (measured, SHA-804:
   probes:SHA-804-moe-decode/README.md): the chained layer takes 159 µs over cold weights, and removing gate/up's and down's routed math changes that by
   +1.0 ± 0.8 µs. One or four K tiles in flight instead of two, or prefetching further ahead, change it by under 2 µs. Whole-wave
   grids were not built; folding the shared expert's CTAs into the routed ones, which removes its extra wave, did not help
   ("Tried"). Unverified: that the `membar` comes from down's split-K counters and last-arrival combine.
4. **The MoE overlap window gets nothing from overlap.** In the graph, the window `moe_mixed_down > gemv_hc_down_inject
   > gemv_hc_up` (46 per step) moves 1,110 MB at 195 GB/s, 0.98 ms over plan at 235 GB/s, the top row of the windowed
   ranking; the DeltaNet window of the same step runs at 233 GB/s, above its kernels' isolated 208–215 GB/s (measured:
   probes:SHA-977-window-ranking/README.md, probes:SHA-941-hc-down/README.md).
5. **Pre-wait weight streams under PDL.** At `e508b05` (PR #89), `moe_mixed_gate_up` and `moe_mixed_down` called
   `pdl_entry()` as their first statement with no pre-wait prefetch, unlike the dense GEMVs. Since SHA-995 (PR #126),
   `moe_mixed_gate_up` prefetches the shared expert's rows before `pdl_wait()`, then fences and calls
   `pdl_launch_dependents()`, and `moe_mixed_down` prefetches both its shared rows and its routed tiles (reading `ids`
   with `__ldcg` as a hint) before `pdl_entry()` (code: `MOE_MIXED` in `src/codegen.rs`). That gained a median
   0.28 ms/step and cut the MoE windows by 255 µs/step, leaving them ~1.25 ms over plan at 235 GB/s (measured:
   probes:SHA-995-moe-down-prefetch/README.md). `moe_mixed_gate_up`'s routed tiles still wait on the router's `ids`
   (code), only 18 of 81 shared gate/up CTAs (~0.38 MB) enter before `ids` arrive (measured: SHA-942 E5), and
   `moe_router` still calls `pdl_entry()` first because prefetching its 2.6 MB weights before its wait only stole DRAM
   time from `gemv_hc_up` (measured: SHA-942 E1).
6. **Ten experts per launch pay a fill-and-drain cost.** The same grouped NVFP4 gate/up kernel reads 228–234 GB/s with
   20 or 40 experts per launch and 220–223 GB/s with 10, captured in a graph or not; nsys shows a 2.1 µs gap between
   launches (measured: PR #20, SHA-804).
7. **Shared-memory bank conflicts are real but cheap.** The shared expert's `mx8_dot` reads with a 32-byte stride for
   16-byte loads, a 2-way conflict; Nsight Compute estimates 3.9% for `moe_mixed_down` (measured: SHA-941 ncu section).
8. **Expert-set rotation matters for timing.** Random expert draws from one weight table read up to 10% faster from L2
   reuse, so the bench rotates sets so that no expert is reread within 3 × L2 (measured: `docs/kernels.md` Part 4). The
   MoE layer bench moved to rotated 35.3 MB sets in PR #45; rows before and after are not comparable. **3 × L2 was not enough
   either:** it gave Flash Next 3 sets, and gate/up and down take 124.1 µs over 3 sets, 127.1 over 5, 135.6 over 8, 136.7 over
   16, 138.2 over 48 and 141.5 over 192. Reading the same 3 sets through new addresses each round still takes 127–128 µs, so
   most of the speed-up is weights left in L2 (measured: probes:SHA-804-moe-decode/README.md). Since SHA-804 the bench uses at least 16
   sets when the model has the experts for them.
9. **No cross-step L2 reuse to count on.** A step streams 7.3 GB through the 24 MB L2, so a hot expert's weights are
   evicted long before the next token's layer reads them again (unverified inference from the byte budget; the skew in
   [../moe-routing-flash-next.md](../moe-routing-flash-next.md) does not change that at M = 1).
10. **About 24 µs of down runs after gate/up ends, and most of that is not bandwidth.** Block timestamps show it. With its
    weights already in L2, down still adds 13.4 µs to the chain with plain loads, and 16.2 µs when each block reads one expert
    (measured: probes:SHA-804-moe-decode/README.md). So the tail is mostly down's own execution behind the barrier between the kernels
    (unverified inference from the two measurements).
11. **What is left is 8–12 µs a layer**, the chained layer's 159 µs against the 147–151 µs of loads alone: at most 0.4–0.6 ms of a
    31.4 ms step (unverified inference from SHA-804's measurements). Only a design that runs down's math while weights still load
    could reach it, such as gate/up and down merged in one persistent kernel. Not tried yet; tracked as open ticket **SHA-1427**.

## Tried, and what happened

| change | result | How known |
|---|---|---|
| One grouped launch for all top-k experts instead of a launch per expert (Qwen3-30B-A3B) | decode estimate at 32K 42.99 → 40.64 ms (23.3 → 24.6 tok/s) | measured: PR #34 |
| Composed Flash Next layer: grouped NVFP4 routed GEMVs, MXFP8 shared GEMVs, `silu_mul` over 11 slots, `moe_combine` (7 launches) | 161.7 µs (217 GB/s) | measured: PR #34 |
| F9: routed NVFP4 and shared MXFP8 gate/up with SiLU and the shared gate in one kernel; routed and shared down with the combine in the last arrival's reduce (3 launches) | 142.1–148.3 µs against 160.9–162.1 µs for the 7-launch layer in the same session | measured: PR #39 |
| All loads of a 4-tile group before the math; one global scale per tile | grouped NVFP4 gate/up 211 → 220–223 GB/s; the 4-scales-per-lane version had regressed to 198 GB/s at 68 registers | measured: PR #20 |
| Split K to the 20-warps-per-SM knee, without the dense GEMV's one-wave cap (the shared expert's CTAs fill the tail) | adopted in F9 | code: `knee_splits`, `plan_moe_mixed` in `src/plan.rs` |
| Shared down rows summed in f64 in the down partials, so a row sum past the f32 range survives the gate | adopted, no bandwidth cost measured separately | code: `MoeMixedPlan::dn_workspace_bytes` in `src/plan.rs`; PR #42 |
| PDL phase 2 on the decode graph: dense GEMVs prefetch before the wait, MoE kernels wait first | `moe_mixed_down`'s critical-path time rose 1.08 ms per step while the step fell 0.56 ms overall | measured: probes:SHA-948-pdl/README.md |
| SHA-995: `moe_mixed_gate_up` waits, fences, then releases `moe_mixed_down`; down prefetches its routed tiles (reading `ids` with `__ldcg` as a hint) and both kernels prefetch the shared expert's rows before their wait | adopted. Paired 4K step against main `68db8e5`, 6 of 6 pairs faster (p = 1/64): median 0.28 ms per step (about 0.8%), mean 0.74 ms inflated by one slow base run, sign-test bounds +0.02 to +3.16 ms. Greedy output identical in all 12 runs. The chained layer in `verify` gained about 5 µs per layer | measured: probes:SHA-995-moe-down-prefetch/README.md, runs `2026-12-11-SHA-995-step-*` |
| SHA-942 E1: `moe_router` variants in `verify` (rotated weights, beside the lane): each lane's 10 weight vectors in registers before the PDL wait; a one-warp top-k; both; each CTA's rows L2-prefetched before the wait | registers before the wait: router PDL-chained to itself 17.6 → 12.4 µs (8 of 8 rounds; 211 GB/s), plain 16.2 → 17.4 µs, MoE layer chain −1.95 µs median (5 of 8). One-warp top-k: no change, plain or chained. L2 prefetch: router chain −2.1 µs but MoE layer chain +4.0 µs (5 of 5 slower). **Not adopted:** the paired 4K step against main `de0ae17` found no gain: the change was slower in 5 of 6 pairs (differences, base minus change: +0.022, −0.112, −0.641, −0.056, −0.033, −0.101 ms; mean −0.153 ms). p(slower) is 0.031 by the exact one-sided randomization test on the mean over all 64 sign assignments (SHA-1057's `paired.py`); a sign test on the count alone gives 0.109. The judge's verdict was NO GAIN, not SLOWER, which needs p ≤ 1/64. In the trace the router is charged 412 µs less per step and `gemv_hc_up`, the bandwidth-bound kernel before it, 433 µs more: the router's 2.6 MB stream during `gemv_hc_up` and take DRAM time from it. The change was reverted; its commits stay in SHA-942's history (`b880620`, `826a0be`). The router-on-router chain had overstated the gain because its predecessor leaves DRAM idle. With its weights in registers the router still costs 10.9 µs per launch, all of it after the wait | measured: probes:SHA-942-moe-router/README.md |
| SHA-942 E4: `%globaltimer` stamps per phase in `moe_router` and `moe_mixed_gate_up`, `verify`'s `moe layer pdl` row, main's router (beside the lane, 3 rounds, means over 32 layers) | after the wait: staging `x` 0.93–1.12 µs; the 2.62 MB weight stream 12.4–13.9 µs (189–211 GB/s); the counter 0.79–0.90 µs; loading the keys 0.31–0.33 µs; the top 10 2.21–2.25 µs; softmax and the ids write 0.31–0.34 µs; the handoff to gate/up's wait release 0.92–0.93 µs in each run's first 32 layers and 3.09–3.26 µs after them (the second value is an artifact of the stamps' own printf: E5). The last shared gate/up CTA entered before the router's ids in 0 of 32 layers in every line. The stamps add about 0.4 µs to the router-only row | measured: probes:SHA-942-moe-router/README.md, runs `2026-12-13-SHA-942-e4-*` |
| SHA-942 E5: E4's stamps logged per layer and split into replays offline; gate/up counts its CTAs that entered before the router's ids | the PDL handoff is 0.94–1.17 µs in every replay (plain launch 2.9–3.3 µs). 125 of 125 routed and 18 of 81 shared gate/up CTAs entered before the ids, in every layer; the last shared CTA issued its prefetch about 70 µs after the ids. Phases otherwise as E4 | measured: probes:SHA-942-moe-router/README.md, runs `2026-12-13-SHA-942-e56-e5-*` |
| SHA-942 E6: the router's top 10 by a threshold (the 10th largest of 16 group maxima, at most 320 candidates) and a parallel rank, no serial rounds; same ids and weights | top-10 phase 2.21 → 0.42–0.51 µs. `moe layer pdl` faster in 7 of 9 rounds (median −2.3 µs per layer). `moe_router` row 16.1 → 18.3 µs, its all-tie input (zero weights) being the rank scan's worst case; variants with one atomic per warp, an early-exit scan or a warp per candidate read 18–23 µs there. The first paired 4K step (10 pairs, against main `9c11372`) gave NO GAIN: mean d +0.111 ms per token, faster in 8 of 10 pairs, p(gain) 0.057 > 1/64. A pre-registered 29-pair series (`e6p29`) was INCONCLUSIVE: 2 runs failed at startup with `CUDA_ERROR_OUT_OF_MEMORY` (fixed by SHA-1269). **Adopted:** the 29-pair rerun on main `1b8bb22` (`e6r29`) gave GAIN, mean d +0.063 ms per token (0.19% of a 33.45 ms step), faster in 19 of 29 pairs, p(gain) 0.0023; pair 16 was rerun after the harness killed the runner mid-run (disclosed; without it, 28 pairs give p 0.0041). Greedy output identical in all 58 runs | measured: probes:SHA-942-moe-router/README.md, runs `2026-12-13-SHA-942-e56-*`, `2026-12-14-SHA-942-e6step-*`, `2026-12-1{6,7}-SHA-942-e6r29-*` |
| SHA-1432 (PR #235, merged `dc4f799`): the width layer (`moe_mixed_gate_up_m<M>`, `moe_mixed_down_m<M>`) with work per row removed: a block stages its rows' activations once, decodes each NVFP4 weight once for all rows, runs the shared expert's sums in f32 with f64 as a fallback, finishes its rows' SiLU at once in f64 (one lane per row), and loads a half tile's partial sums together. Gate/up asks for one block per SM | **Adopted, same bits.** Both launches on recorded routes: 219.7 → 215.5 µs at M = 2 (222.8 → 218.6 in 8 later pairs), 424.2 → 396.0 at M = 5 (7 clean pairs, `r10` excluded for `cpu_shared: yes`), 739.8 → 708.8 at M = 8 (3 pairs). In a chained 48-layer pass without attention at M = 5, gate/up saved 0.83 ms and down 0.28 ms of the 6.01 ms total gain. Nsight Compute at M = 8, gate/up: 434.9 → 365.9 µs, registers 250 → 150, one block per SM and 1.96 M DRAM sectors before and after | measured: probes:runs/2026-12-29-SHA-1432-r*, probes:runs/2026-12-30-SHA-1432-r* (excluding `r10`), probes:SHA-1432-verify-width/results/spark-5-2026-12-29/ |
| SHA-1432: fewer rows per pass over the weights at M = 5 and 8 (80 to 128 registers, 2 or 3 blocks per SM), to test whether registers limit the layer | **Slower**, 2.7 to 46%. One block per SM already keeps DRAM busy. Screened on spark-1 with other models loaded | measured (screening only, not a spark-5 timing): probes:SHA-1432-verify-width/README.md, `moe/` |
| SHA-1432 (PR #235): `moe_router_m<M>` ranks each row on its own warp, not one row after another | **Adopted, same ids, weights and groups.** 18.6 → 18.9 µs at M = 2, 23.8 → 20.8 at M = 5, 32.8 → 25.0 at M = 8, on random weights (−0.10 ms in the chained M = 5 pass) | measured: the same runs; probes:SHA-1432-verify-width/ `router/` |
| SHA-1466 (PR #244, merged `b5844d2`): `ids`, weights, activations, gate and width groups read with plain loads in place of `__ldg` / `const __restrict__`, which promises constant data that the kernel before is still writing (`knowledge/gb10.md`, "Measuring on GB10") | **Adopted for correctness, at a possible small cost.** Over 40 processes per build on 16 sets, `moe layer pdl` 157.9 → 159.7 µs on average (difference +1.81 µs, 95% −0.35 to +3.97), unchained 167.7 → 168.4 (+0.78 µs, slower in 37 of 40 rounds). The 4K decode step was 0.055 ms (0.17%) slower on average over 6 pairs, p(slower) 0.28 (+0.030 ms over the 5 clean pairs; pair 5's base run `b5` read `cpu_shared: yes` and is not cited): no slowdown shown, up to about 1% not ruled out. Issuing every load of down's combine before testing the gate gave +0.13 µs chained (95% −2.05 to +2.30) and was not adopted. The chained row lands near 155 or near 166 µs from one process to the next on every build, so a few pairs of it decide nothing | measured: probes:SHA-1466-pdl-step-inputs/README.md |
| SHA-804 (PR #218, merged `699cf2b`, bench changed to ≥ 16 sets; kernels unchanged): `moe_mixed_gate_up` and `moe_mixed_down` variants in the PDL chain (159 µs a layer, cold synthetic weights, outputs bitwise equal unless the math was removed) | no routed math +1.0 ± 0.8 µs; shared CTAs first −0.4 ± 0.8 (gate/up) and +4.6 ± 1.0 (down); one K tile in flight −0.6, four −0.5; two in down −0.3; prefetching 2 or 4 tiles ahead +1.7 and +1.5; plain or `__ldcg` loads in place of `__ldcs` +0.7 ± 0.9; the shared expert folded into the routed CTAs +0.8 to +4.8. None adopted | measured: probes:SHA-804-moe-decode/README.md |
| SHA-804: the shared expert folded into down's routed CTAs, in the real engine (the checkpoint cut to four layers, 1,498 blocks of four tokens in random order) | saves 1.9 ± 5.2 µs (shared rows first) and 1.2 ± 5.0 µs of a 6.565 ms four-layer step: no gain shown. Output ids identical over 3,000 tokens. Not adopted | measured: probes:SHA-804-moe-decode/README.md (`step/r1-judge.txt`) |
| SHA-804: would releasing down per expert, not per layer, help? | The ten experts' gate/up outputs are ready at 126–135.5 µs, because all ten run at once, so a typical down block would start only 3–4 µs earlier. Not built | measured (the stamps), inference (the gain): probes:SHA-804-moe-decode/README.md |
| gb10-kernel-lab: profile vLLM's b12x prefill MoE kernel (4,096-token chunks) toward a rewrite | it filled L2 from DRAM at 178 GB/s, 75% of achievable, reading only 8% more than the unique bytes; the rewrite was stopped as worth 3–5% of prefill. Prefill, not decode, but the same lesson: measure the floor before a rewrite | measured: lab:REPORT.md §13.11 |

## Published, not yet tried on GB10

Looked up 2026-12-02 and 2026-12-10 (FlashInfer v0.7.7, SHA-1194); each PR's title, date and quoted numbers were read
from the PR itself that day, and TensorFold's kernels from its source at `202e7e26a` with their commit messages.
Numbers are the authors'. **Of the published MoE decode kernels found, only TensorFold's NVFP4 expert kernel reports
GB10 measurements of its own changes.** The fastest FlashInfer SM12x kernels are gated to compute capability 12.0 and
tuned for the RTX PRO 6000's 188 SMs. Re-derive any of them for 48 SMs before trusting it.

| technique | source, license, date | reported result | what it would test here |
|---|---|---|---|
| One launch for M ≤ 8 that reads the router's top-k ids directly (no routing pre-pass), CUDA-core FP4 dot products with non-coherent loads and an L2 prefetch, SwiGLU fused, phases separated by a grid barrier, grid sized to the fewest CTAs that finish in the fewest rounds | FlashInfer b12x "direct micro" MoE: PR #3066 (merged 2026-04-15), PR #6211 (merged 2026-10-28), Apache-2.0 | RTX PRO 6000: 24.2 µs at 1 token, 8 tokens 118.0 → 88.7 µs. The 8-token path is gated to cc 12.0 | Whether one launch with a grid barrier beats F9's two launches on 48 SMs. A grid barrier needs every CTA resident at once (at most 6 CTAs of 256 threads per SM here), which caps the CTAs that stream weights |
| Persistent cooperative W4A16 MoE kernel at 1 token; PDL-chained tiles at 4 and 16 tokens | FlashInfer PR #9572, Apache-2.0, merged 2026-12-02 | RTX PRO 6000 at 1 token: 16.45 µs against 20.53 µs for stock b12x. Gated to cc 12.0 and validated SM counts, so GB10 is excluded | A persistent MoE kernel, the one shape SHA-804's measurements leave open (items 10 and 11 above; tracked as **SHA-1427**) |
| Low-M MXFP8 grouped GEMM with a direct BF16 top-8 combine, chained with PDL | SGLang PR #53369, Apache-2.0, merged 2026-11-27 | RTX PRO 6000 and RTX 5090: −0.49 to −0.77 ms per decode step | The PDL chaining between grouped GEMM and combine; since SHA-995 (PR #126) `moe_mixed_down` prefetches both shared rows and routed tiles before waiting, while `moe_mixed_gate_up`'s routed tiles still wait on `ids` |
| Two kernels: gate/up with SwiGLU and no sort or gather, then down with an FP32 top-k weighted reduction | FlashInfer PR #4310, Apache-2.0, open since 2026-08-01 | RTX PRO 6000: 2.17× over CUTLASS at M = 1 | Nothing new: the same split as sparkforge's `Bf16Fused` and F9 layers (code: `MoePath` in `src/plan.rs`) |
| Few-row grouped GEMM for 2–8 tokens with an expert/entry table built in shared memory, fused with activation quantisation | llama.cpp PR #32065, MIT, merged 2026-11-17 | On GB10 by its authors: the few-row path pays from 2 tokens; Qwen3.6-35B-A3B 1.03–1.10× at 2–8 tokens | Built on CUDA cores in SHA-979 (PR #160) and refined in SHA-1432 (PR #235): read each distinct expert once for every token row that picked it |
| Overlap the routing front end with weight streaming, for example an L2 prefetch of the first experts' weights | lab:REPORT.md §13.11 (2026-11-19), proposed for b12x prefill, not built | – | Done for decode in SHA-995 (PR #126): `moe_mixed_down` prefetches its routed tiles once `moe_mixed_gate_up` releases `ids` |
| A shared-expert decode kernel that loads its weights before `griddepcontrol.wait`, with PDL off by default (the launch's predecessor must not write those weights) | cuDNN `MoeGroupedMatmul/shared_expert_decode` documentation (NVIDIA, SM100-class), read 2026-12-10; documentation only, so an idea | none quoted for GB10 | Adopted in SHA-995 (PR #126): the shared expert's rows depend on no routing, so both F9 kernels stream them before their wait |
| A persistent MoE decode megakernel whose prefetch warps fetch future expert-weight tiles while compute warps work on the current one, ordered by readiness flags and TMA | MonoMoE, arXiv 2609.04244 (2026-08-19); license not checked, idea only | GPU not named in what was read | An alternative to prefetching across a launch boundary; it needs co-resident persistent CTAs, against F9's two launches (tracked as **SHA-1427**) |
| Expert-major plan built on the GPU (`items` = expert, first row, count; `members` = the rows), then one warp per 32 output columns of one expert over the whole K, with `mma.sync m16n8k16`: up to 16 token rows as the A operand, FP4 pairs converted to BF16 as the B operand, the E4M3 block scale applied to each MMA output. No split-K | TensorFold `202e7e26a` (github.com/ashhart/TensorFold, Apache-2.0), `zig/kernels/cuda/nvfp4_experts.cu`, `experts.cuh` | No isolated number published; the same kernel serves 1 to 16 rows | The M = 2..8 verify step (built on CUDA cores in SHA-979 / SHA-1432): this would test one `mma.sync` path from M = 1 up, reading each distinct expert once per window. At M = 1 it wastes 15 of 16 MMA rows, which is free if the kernel stays bandwidth-bound (unverified on GB10) |
| Equal waves, plus two warps per unit (16 columns each) when every half unit fits the grid, so a one-row plan (Flash Next's 11 items) streams with twice the warps | TensorFold `202e7e26a` (github.com/ashhart/TensorFold, Apache-2.0), `nvfp4_expert_waves` and the half-unit form in `nvfp4_experts.cu`, commit `0afe9dd51`, 2026-10-28 | On GB10 by its authors: gate/up −6% at one row, −11% at four, −2% at five and eight; down −1.5% at four and five. Tokens unchanged | Wave tails (`moe_mixed_gate_up` 1.43 waves, `moe_mixed_down` 2.45), though SHA-804 found no gain from more loads in flight or from folding away the shared expert's wave. Our kernels split K with a last-arrival merge, so the dealing must keep each tile's split order |
| Two weight stages in registers (16-byte non-coherent loads, refilled right after each is summed) instead of a shared-memory ring on sm_121 | TensorFold `202e7e26a` (github.com/ashhart/TensorFold, Apache-2.0), `nvfp4_experts.cu`, commit `5c592f40f`, 2026-11-19 | On GB10 by its authors: the shared ring halved resident blocks and cost 1.8%; the register ring was level | More bytes in flight per warp at the same occupancy; relevant while `moe_mixed_gate_up` is held to 3 CTAs per SM by 80 registers |
| Router GEMV and top-k in one launch: each thread loads its slice of its expert's row into registers **before** the PDL wait, then reads `x` after it; the last CTA to arrive runs softmax and top-k in one warp with register shuffles, no block barriers (256 experts, top 8 at most) | Sparkles (github.com/devteapot/Sparkles), `src/models/qwen4/kernels_moe.cu`, `moe_router_bf16_topk_fused_kernel`, pushed 2026-12-10; **no license**, ideas only | A GB10 engine; no isolated router number published | Both halves tested in SHA-942: pre-wait weights in registers only moved DRAM time into `gemv_hc_up` (E1, not adopted), and the parallel threshold top-k was adopted in PR #147 (E6) |
| Two GEMMs with different K whose outputs are summed, computed into one FP32 accumulator per output tile (their "join" kernel, which also overlaps an all-reduce) | [Narrow Kernels](https://bfl.ai/research/narrow-kernels), Black Forest Labs, 2026-12-23, read 2026-12-24; a blog post, ideas only | B200 and H200, 1 to 8 GPUs: the join takes 97–120% of the time of its slower part alone | Nothing new at batch 1: `moe_mixed_down` already sums the routed splits and the shared expert's row and rounds once (code: `src/codegen.rs`). The all-reduce half needs several GPUs |
| Router GEMV rewritten in CUDA in a vLLM kit for DeepSeek-V4.1 | jayleaton/deepseek-v41-tensorfold-spark (Apache-2.0), read in the 2026-11-18 TensorFold study | +4–7% decode | In SHA-942 (PR #147), E6 cut `moe_router` in the graph from 0.942 to 0.852 ms/step; reducing router weight bytes with MXFP8 is tracked in **SHA-976** (`Soon`) |
| SM120 NVFP4×NVFP4 CuTe-DSL MegaMoE (persistent megakernel, single- and multi-rank EP) and the nosync large-EP follow-up (across hosts, up to 32 ranks, up to 224 tokens per rank), with shipped tuning artifacts: a decode policy, compact profiles, a fitted cost model and allowlisted token counts, heuristics tuned for DSV4-Flash and GLM5.3-Flash | FlashInfer PRs #4874 and #9657, Apache-2.0, merged 2026-12-02/03 | RTX 6000D with ConnectX-8 hosts: EP8, 1 → 128 tokens per rank, DeepSeek-V4.1-Flash 181.6 → 723.1 µs and GLM-5.3-Flash 171.0 → 597.9 µs (1.2–1.75× over `main`); EP16 across hosts 1.3–2.3× over cake. **Not applicable at batch 1**: every number is expert parallelism across ranks, and the cc gate is 12.0 | No kernel to port at batch 1 on one device. The fitted-cost/allowlist methodology is a cross-check for wave sizing: how FlashInfer decides which token counts a specialised kernel handles, and what it fits the cost model to |
| Unified SM120 NVFP4 MoE with a fused prefill: a 32-CTA routing histogram fused with per-token quantization, then scan and scatter, and GEMM2 summing into the BF16 output with `red.global.add.noftz.bf16x2`; `mma.sync kind::mxf4nvf4` only | SGLang PR #56196, open since 2026-12-08; license not shown on the PR page, idea only | RTX 5090: 32K MoE time 394.5 → 85.8 ms; layer 0 at T = 8,192 597.4 µs | The same structure as SHA-759 and SHA-777. Fusing the histogram into the quantizer would save `moe_route_count`'s pass over the ids (0.10 ms a layer, 4.7 ms over 48 layers for the whole table since SHA-1429/SHA-1457) |
| The router's top-k fused with a per-CTA expert histogram, then a prefix scan and scatter | FlashInfer fork local-inference-lab PR #478, merged 2026-12-15; license not shown on the PR page, idea only | RTX PRO 6000: +1.7% to +2.4% at M = 512–1,024, −1.4% at 2,048 | Fusing `moe_route_count` into `moe_prefill_topk`; small at best, as the route table is 4.7 ms of 945 ms per 16K prefill (SHA-1457) |
| Rows sorted by expert once, each token quantized once, the router top-k in one kernel (CUTLASS grouped GEMMs) | qvac-fabric PR #659, open since 2026-12-03; license not shown on the PR page, idea only | On GB10 by its authors, Inkling-2-Mini: pp16384 1,952 → 2,708 tok/s (ubatch 2,048) | A GB10 confirmation of SHA-777's layout; nothing to port (CUTLASS grouped GEMMs) |
| An activation-stationary grouped `down`: each persistent CTA keeps a 64-row activation tile in shared memory and walks its expert's N tiles, fed by TMA | Legion PR #330, Apache-2.0, merged 2026-12-10; idea only, no code taken | On GB10 by its authors: `down` with W4A4 inputs and BF16 output 2.18 → 1.84 ms a layer at 4K | Tried and adopted in SHA-1455 (PR #232) on the grouped NVFP4 `down`: see [prefill-gemm.md](prefill-gemm.md), "Tried" |
| Routed experts at 1 to 128 rows in one persistent launch: fc1, SwiGLU and fc2 together, after a launch that fuses the router, routing and quantization | TensorRT-LLM PR #24188, merged 2026-12-17; GitHub detects no standard license for the repository, so check the file headers before porting | RTX PRO 6000 ×4, DeepSeek-V4.1-Flash; not compared with this layer | The closest published match for merging gate/up and down (**SHA-1427**). Its grid must be re-derived for 48 SMs |
| PDL between MoE launches at M = 1, among other MoE and NVLS kernels | SGLang PR #59476, Apache-2.0, merged 2026-12-24 | GB300 and B300: 1.01–1.07× at M = 1 | Nothing new: this chain already uses PDL (SHA-948, SHA-995) |
| Expert weights stored as random seeds plus a scale per group, 1 to 3 bits a weight | FlashInfer PR #10554, Apache-2.0, merged 2026-12-10, experimental | – | Fewer bytes, but the model would need requantized weights, so it would not run as built |

## Open questions

- **Can `moe_mixed_down` stream its weights during `moe_mixed_gate_up`?** Answered in SHA-995: yes, and the
  step got about 0.28 ms faster (median, paired rule; see "Tried, and what happened"). `moe_mixed_gate_up` waits,
  runs a device-scope fence, then calls `pdl_launch_dependents()`. A release fence before `launch_dependents`
  synchronizes with the start of the dependent grid (published: CUDA Programming Guide 13.5, "Fine-Grained
  Synchronization", updated 2026-10-31), so `moe_mixed_down`'s CTAs start after the router's `ids` are released.
  Down reads `ids` with `__ldcg` (the buffer is one output reused by every layer, and L1 is not coherent) only as a
  prefetch hint: its loads after the wait read `ids` again, so a stale id costs a wasted prefetch, never a wrong
  result (code: `MOE_MIXED` in `src/codegen.rs`). Both kernels also prefetch the shared expert's rows, which depend on
  no routing. The nsys window ranking shows the time moving as intended: `moe_mixed_down` is charged 1,118 µs less
  per step and `moe_mixed_gate_up` 865 µs more, since down's weights now stream during gate/up; the MoE windows net
  −255 µs per step and still run about 1.25 ms over plan at 235 GB/s (measured, one trace per build:
  probes:SHA-995-moe-down-prefetch/README.md). Still open: whether gate/up's routed tiles can start earlier (they
  depend on the router, which runs right before it).
- **How much do registers and wave tails cost?** Answered in SHA-804: nothing measurable. Without the routed math the chained
  layer is no faster, and folding away the shared expert's wave does not help (item 3 and "Tried"). The old target, 90% of 262.6
  GB/s, is about what loads alone reach over this layer's bytes.
- **Would one merged persistent gate/up and down kernel recover the 8–12 µs a layer? (Open: SHA-1427.)** Decision
  experiment: a load-only version of the merged grid first, on 48 SMs; build the math only if that beats the 159 µs chain
  by more than 5 µs. The gain is capped at 0.4–0.6 ms a step (unverified inference from SHA-804's measurements, item 11).
- **Can quantizing the router weights to MXFP8 cut the router's 0.85 ms/step? (Open: SHA-976, `Soon`.)** Flash Next's
  router reads 2.6 MB of BF16 weights per layer (125.8 MB/step) and is charged 0.852 ms/step after SHA-942 E6 (measured:
  probes:SHA-942-moe-router/window-rank-e6-vs-main.txt). Storing router weights in MXFP8 would roughly halve those weight
  bytes (~1.35 MB/layer, ~65 MB/step), saving ~0.23 ms/step at the 262.6 GB/s floor (unverified arithmetic from planner
  byte counts). Decision experiment: check whether MXFP8 router weights preserve expert selection and end-to-end
  checkpoint accuracy (`SHA-773` / quality bar) before timing a paired 4K decode step.
- **Can the router stop being a serial 0.9 ms per step? (Partially answered in SHA-942, PR #147; weight-format follow-up
  is SHA-976 above.)** Before E6, `moe_router` was charged 0.937 ms per step against a 0.479 ms
  floor at 262.6 GB/s (measured: probes:SHA-995-moe-down-prefetch/window-rank-base-vs-prefetch.txt); after E6 it is
  charged 0.852 ms (0.37 ms over floor, measured: probes:SHA-942-moe-router/window-rank-e6-vs-main.txt). It calls
  `pdl_entry()` first, so none of its 2.6 MB starts loading before the previous kernel ends, although the weights depend
  on nothing in the step; the dense GEMVs prefetch theirs before the wait (code: `MOE_ROUTER` and `GEMV_MX8` in
  `src/codegen.rs`). Its 23% occupancy at `b5efc54` (measured: ncu summary) follows from one warp per expert row, 512
  warps in all, so more CTAs over the same warps would not raise it (unverified inference). Its last CTA takes the
  top 10 in 10 rounds of two block barriers each (code, before SHA-942's E6). Without overlap a 2.62 MB launch in a graph reads at most
  237.7 GB/s, about 11.0 µs (measured: [../gb10.md](../gb10.md) bandwidth table). Decision experiments (SHA-942): the
  isolated router with the top-k skipped, with all 10 loads per lane issued at once, and with a one-warp top-k, to split
  its time between the stream and the tail; then the `moe layer pdl` row with the router's weights in registers or L2
  before its wait. Answered (SHA-942, "Tried, and what happened"): loading the weights before the wait only moves
  their DRAM time into `gemv_hc_up`, and the step does not gain. A one-warp top-k gave no measurable net change, plain or chained. That
  tests one implementation (still 10 serial rounds), not the cost of the barriers alone, which was not isolated.
  E4 and E5 (SHA-942, "Tried, and what happened") split the router's time after its wait into phases. The part a
  redesign could remove (the counter, loading the keys, the top-k, the ids write and the handoff) is about 4.6 µs
  per launch in the PDL chain, and the top-k is the largest fixed piece at 2.2 µs (measured). The PDL handoff is
  0.9–1.2 µs in every replay (E5). E4's second regime of 3.1–3.3 µs was an artifact of its own printf. A router
  that writes only its logits, with each `moe_mixed_gate_up` CTA taking the top 10 itself, is dropped. The top-k
  would stay on the critical path inside gate/up, so only the counter and the write (about 1.1 µs) would go. And
  something would still have to publish the current token's ids for `moe_mixed_down`'s prefetch, which reads
  `ids` as a hint, or that prefetch would fetch the previous token's experts.
  E6 replaced the 10 rounds with a group-maximum threshold and a parallel rank (same ids, same order). The top-k
  phase fell from 2.2 to 0.5 µs, and `moe layer pdl` was faster in 7 of 9 rounds. But the paired 4K step judged
  NO GAIN: the mean was +0.111 ms per token and the change was faster in 8 of 10 pairs, but p(gain) was 0.057
  (measured). A pre-registered 29-pair rerun on main after SHA-1269 judged GAIN: +0.063 ms per token, p(gain)
  0.0023 (measured), and E6 is adopted (SHA-942, PR #147). The step gain is about 1.3 µs per router launch, within the
  1.7 µs the top-k phase lost (unverified inference from the two measurements). Answered: **how many pairs a 0.1 ms change
  needs.** With the sd of the pair difference measured at 0.160 ms, a simulated exact test over 29 pairs has power
  0.65 at +0.079 ms and 0.85 at +0.100 ms (probes:SHA-942-moe-router/README.md, `e6p29-judge.py power`); 29 pairs
  found a +0.063 ms change. Smaller step changes need more pairs or a metric with less spread. Still open:
  - **How much of a shorter router the shared prefetch absorbs.** Gate/up's 206 CTAs do not all fit at once. In E5,
    125 routed and 18 of the 81 shared CTAs were resident before the router's ids in every layer, and the last
    shared CTA issued its prefetch about 70 µs after them (measured). So only those 18 shared CTAs' rows, about
    0.38 MB, can stream during the router (unverified inference from the CTA count and the row size). That bounds the volume of
    DRAM reads a shorter router can push into gate/up, not the time. 0.38 MB moves in 1.5 µs at 262.6 GB/s, but that
    is a best-case transfer time: under contention or queueing the same rows take longer (2.0 µs at 190 GB/s), and
    the timestamps record when the prefetch was issued, not when the rows arrived. These measurements leave the
    exposed delay unbounded. Nsight Compute's L2 miss counters on gate/up's shared CTAs would measure cache traffic
    only; they cannot say whether the rows were usable before or after the handoff. Decision experiment if it
    matters: insert a spin of 0, 2, 4 and 8 µs in the router's last CTA before it writes the ids, in both main's
    router and E6's (whose top-k phase is about 1.7 µs shorter, measured: 2.21 against 0.42–0.51 µs), and time the
    `moe layer pdl` row and gate/up's first-to-last CTA span. The slope of the layer time against the added delay is
    the layer's sensitivity to a later handoff; it cannot show what an earlier one saves, since every spin moves the
    handoff later. The gap between E6 and main at the same spin measures an earlier handoff under comparable
    conditions. If that gap is smaller at a spin of 0 than at 4 or 8 µs, other work overlapping the handoff masks
    part of a shorter router at zero delay. That result does not say whether the work finishes before or after
    the original handoff: a prerequisite ready 1 µs after it also hides the gap at a spin of 0 and exposes it at 4.
    Saying when the shared rows become usable needs completion timing, such as a stamp taken in gate/up after its
    first read of a prefetched shared row returns, on both sides of the handoff.
  - **Fixed in SHA-1432 (PR #235, 2026-12-29): `verify`'s `moe_router` row timed an all-tie input before then, so every
    earlier isolated router time from it is wrong**, the width routers' most of all: 45.0 µs at M = 5 and 65.7 at M = 8,
    against 23.9 and 32.8 for the same kernels on random weights (measured: probes:SHA-1432-verify-width/README.md,
    `router/`; probes:runs/2026-12-29-SHA-1432-r{1,2,5}-main). It streamed zero weights, so every logit was 0 and the
    keys ordered by id alone (code). A data-dependent top-k paid its worst case there: E6 (main's router since SHA-942)
    and its variants read 18–23 µs against the old router's 16 µs, while the layer rows, whose logits are distinct, got
    faster. On random weights now, `moe_router` reads 16.6–16.9 µs; still judge a router change on the layer rows and
    the step, not on that row alone.
- **Why does Qwen3-30B-A3B's grouped gate/up read 240 GB/s and Flash Next's 223?** Shapes differ (8 experts of
  1,536 × 2,048 against 10 of 1,280 × 2,560), and so do splits per tile. Not explained. Decision experiment: time the
  Flash Next shape with 8 experts and the Qwen shape with 10 in one session.
- **What limits the layer at M = 8? Answered in SHA-1432 (PR #235, 2026-12-29): latency and the reads, not registers or arithmetic.** Gate/up and down take
  708.8 µs (214 GB/s over the recorded 53 experts) after the rework in "Tried", short of the 225 GB/s the ticket aimed at. A gate/up that only
  loads its weights is no faster than the real one (560.4 against 556.3 µs a layer, each ± about 3), so removing more arithmetic cannot reach it. The same reads
  with nothing else on the GPU run at 237 GB/s (measured: probes:SHA-1432-verify-width/results/spark-5-2026-12-29/steps/). Still open: what the
  shared expert's 3.4 MB costs beside them, 43 to 61 µs of gate/up at M = 8 in a screening on spark-1.
- **What does a verify step (M = 2..8) cost? Answered in SHA-979 (PR #160) and SHA-1432 (PR #235).** At M = 5 a layer
  touches about 33 distinct experts (`U = 33`), not 50, so a verify step reads about 10.4 GB against 7.34 GB for one
  token (unverified arithmetic in probes:SHA-979-expert-overlap/README.md from measured routing). The grouped width
  kernels (`moe_router_m<M>`, `moe_mixed_gate_up_m<M>`, `moe_mixed_down_m<M>` for M = 2..8) read each distinct expert
  once for every token row that picked it and run in both `generate --mtp` and `generate --drafter` (code: `src/plan.rs`,
  `src/codegen.rs`, `src/engine/verify_pass.rs`). After SHA-1432 (PR #235), `moe_mixed_gate_up_m<M>` + `moe_mixed_down_m<M>`
  take 396.0 µs at M = 5 (from 424.2) and 708.8 µs at M = 8 (from 739.8), and `moe_router_m<M>` takes 20.8 µs at M = 5
  (from 23.8) and 25.0 µs at M = 8 (from 32.8) (measured: probes:SHA-1432-verify-width/results/spark-5-2026-12-29/).
  Full verify-pass and round measurements are in [gemv-m2-5.md](gemv-m2-5.md).

## Measuring an MoE kernel on GB10

1. `verify <config> --bench` rotates expert sets read from DRAM (at least 16 sets since SHA-804, PR #218; random router
   weights since SHA-1432, PR #235) and checks routing and combine bitwise across replays; keep both when changing the
   kernel.
2. Compare against the same-session main build: single runs of the layer spread several percent (PR #42: 145.5–156.4
   µs over 16 runs, mean 149.9 µs, against main's 149.2 µs in the same session), and `moe layer pdl` lands near 155 or
   near 166 µs from one process to the next on every build, so a few pairs of it decide nothing (measured:
   probes:SHA-1466-pdl-step-inputs/README.md). Use many processes (as in SHA-1466's 40-process series) or interleave both
   kernels in one process (as in SHA-804).
3. Confirm in the graph with `byte_budget.py` and `window_rank.py`, as in [gemv-m1.md](gemv-m1.md#measuring-a-gemv-on-gb10).
   The MoE window is the unit to rank: a faster `moe_mixed_down` can leave the window unchanged.
4. For stalls and bytes, Nsight Compute on `verify`'s launches (`-k 'regex:^(moe_mixed_down|moe_mixed_gate_up)$'`), as
   root, with the cold-L2 default (see probes:SHA-941-hc-down/README.md for the exact command).
