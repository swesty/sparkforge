<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# Playbook: batch-1 decode GEMV (M = 1)

Last checked: 2027-01-02 (no new search of published work; reconciled with sparkforge `7b36968`: SHA-914 128K plain decode at `28d236a`, SHA-1466 PDL ordinary loads in PR #244, SHA-781/SHA-1484/SHA-884 draft head merged, SHA-1426 and SHA-974 closed, SHA-1313 promoted to `Soon` after SHA-1545 `--drafts auto`, and SHA-976 gate prerequisite met). Earlier checks: 2026-12-02 (sparkforge `bcc88bb`; published work looked up the same day); FlashInfer 0.7.7 GB10 numbers added 2026-12-16 (SHA-1267); smaller storage for BF16 weights looked up 2026-12-18 and the 12-bit `lm_head` measured 2026-12-19 and 2026-12-20, the 12-bit HyperConnection down 2026-12-21, both the default since 2026-12-22 (SHA-916); an MXFP8 GEMV on the BF16 tensor cores measured 2026-12-27 and re-timed 2026-12-31 (SHA-1313); block shapes for the MXFP8 GEMV measured, and published M = 1 work since 2026-12-02 looked up, 2026-12-28 (SHA-974, sparkforge `341e695`); a 4-bit `lm_head` for drafts looked up 2026-12-29 (SHA-781, over sparkforge `b68af51`). Labels and source names are
defined in [../README.md](../README.md); hardware numbers are in [../gb10.md](../gb10.md).

**Scope:** one token's `y = W x` for a dense weight matrix: BF16 (`GEMV`), MXFP8 (`GEMV_MX8`) and dense NVFP4
(`GEMV_FP4`) weights with BF16 activations. Grouped routed-expert GEMVs and the router are in
[moe-grouped-gemv.md](moe-grouped-gemv.md). The HyperConnection GEMVs appear here only where they taught something
about GEMVs in general.

## The limit

A decode GEMV reads each weight byte once and does about 1 FLOP per byte (BF16), 2 (MXFP8) or 3.6 (NVFP4 with its scales), far below every ridge point on GB10
([../gb10.md](../gb10.md#compute-peaks)). Its time floor is its bytes over the measured streaming peak:
**t_floor = bytes / 262.6 GB/s**. The planner estimates at 235 GB/s (`target.rs`), so a kernel can beat the planner's
estimate and still be 10% off the floor.

On Flash Next the five dense projections below (`lm_head`, the two fused input and the two output projections; the
HyperConnection GEMVs move another 1.28 GB and get their own playbook) carried about 4.1 GB of the step's 7.34 GB at
`b5efc54`, sitting about 2.4 ms per step over their floor (measured:
probes:SHA-916-decode-byte-budget/budget-sha915-4096.md, recomputed at 262.6 GB/s). Since `--bf16-storage auto` became
the default (SHA-916, PRs #151, #153, #157), lossless 12-bit storage cuts `lm_head` from 1,271.4 to 955.5 MB and the
HyperConnection down linears from 643.6 to 482.9 MB, bringing the context-free step to **6,861 MB** (a 26.1 ms streaming
floor at 262.6 GB/s; code: planner, `docs/performance.md` §2–3) and those five dense projections to about 3.75 GB
(unverified arithmetic: 4,065.5 − 315.9 MB).

## Current best on GB10

Isolated numbers are `verify --bench` at main `835712a` (measured: probes:runs/2026-12-01-SHA-baseline-main-835712a-*).
Graph numbers are the node-level trace at position 4096, sparkforge `b5efc54` (measured:
probes:runs/2026-12-01-SHA-915-nsys-node-4096, joined with planned bytes in
probes:SHA-916-decode-byte-budget/budget-sha915-4096.md). Percentages are of 262.6 GB/s.

**Stale since SHA-1341 (2026-12-25):** the isolated column was read with a timer that left some weights in L2. The shared
rows and the router read 6–12% too fast, the other MXFP8 rows about 1–3%, and Llama's within 2%. With the new timer
`gemv_shared_gate_up` takes 17.3 µs (196 GB/s, 75%), `gemv_shared_down` 10.2 µs (165 GB/s, 63%) and Qwen3-30B-A3B's
`gemv_router` 6.1 µs (86 GB/s, 33%). Every row: [../bench-timing.md](../bench-timing.md).

| kernel | format, N × K | MB per launch | isolated GB/s (%) | in graph GB/s (%) | ms per step over the 262.6 floor |
|---|---|---|---|---|---|
| Flash Next `gemv_lm_head` | BF16, 248,320 × 2,560 | 1,271 | not timed by `verify` | 238 (91%) | 0.50 |
| Flash Next `gemv_lm_head` with `--bf16-storage bf12` (`GEMV_BF12`; the default, `auto`, plans it the same since 2026-12-22) | BF16 in lossless 12-bit rows, 248,320 × 2,560 | 955.5 | 245–246 (93–94%), against 247 for the BF16 GEMV of the same shape in the same runs (measured: probes:runs/2026-12-19-SHA-916-bf12-verify-flash-next-227c106-1 and -2, sparkforge `227c106`) | not traced; the 4K step fell 1.43 ms (below) | not traced |
| Flash Next `gemv_lm_head_draft` (only drafts read it; merged in PR #223, default for MTP in PR #241, also used by DFlash2) | NVFP4 weights, BF16 activations, 248,320 × 2,560 | 357.6 | 241 (92%), 1,485 µs (measured: probes:runs/2026-12-29-SHA-781-draft-head-bench, SHA-781 over sparkforge `b68af51`); shipped 2-tile-group form 240 (91%), 1,491 µs (measured: probes:runs/2026-12-29-SHA-884-head4-pr-bench). Its bar, SGLang's Marlin kernel, would take 1,600 µs at this size (published rate, scaled) | 1.58 ms a launch, median of 75, overlap included (measured share, `cpu_shared: yes` from nsys: probes:runs/2026-12-30-SHA-1484-round-nsys) | – |
| Flash Next `gemv_gdn_in_proj` (fused q/k/v, z, a, b, conv1d epilogue) | MXFP8, 16,480 × 2,560 | 43.7 | 250 (95%) | 229 (87%) | 0.90 |
| Flash Next `gemv_qsa_in_proj` (fused q, k, v, indexer) | MXFP8, 13,952 × 2,560 | 36.8 | 249 (95%) | 230 (88%) | 0.24 |
| Flash Next `gemv_gdn_out_proj` | MXFP8, 2,560 × 6,144 | 16.2 | 235 (89%) | 208 (79%) | 0.58 |
| Flash Next `gemv_qsa_o_proj` | MXFP8, 2,560 × 6,144 | 16.2 | 236 (90%) | 211 (80%) | 0.18 |
| Flash Next `gemv_shared_gate_up` | MXFP8, 1,280 × 2,560 | 3.4 | 213 (81%) | fused into `moe_mixed_gate_up` | – |
| Flash Next `gemv_shared_down` | MXFP8, 2,560 × 640 | 1.7 | 181 (69%) | fused into `moe_mixed_down` | – |
| Llama 3.1 8B `gemv_qkv_proj` | BF16, 6,144 × 4,096 | 50.3 | 251 (96%) | – | – |
| Llama 3.1 8B `gemv_gate_up_proj` | BF16, 28,672 × 4,096 | 235 | 241 (92%) | – | – |
| Llama 3.1 8B `gemv_down_proj` | BF16, 4,096 × 14,336 | 117 | 239 (91%) | – | – |
| Llama 3.1 8B `gemv_o_proj` | BF16, 4,096 × 4,096 | 33.6 | 236 (90%) | – | – |
| Llama 3.1 8B `gemv_lm_head` | BF16, 128,256 × 4,096 | 1,051 | 235 (89%) | – | – |
| Qwen3-30B-A3B `gemv_router` (BF16 path) | BF16, 128 × 2,048 | 0.5 | 95 (36%) | – | – |

Llama 3.1 8B decodes end to end at 15.5 / 15.0 / 12.1 tok/s at 1K / 4K / 32K context against a planner ceiling of
15.5 / 15.1 / 12.2 (measured: PR #26, `docs/kernels.md` Part 4). Inference (unverified): on a dense BF16 model the GEMVs
already run at about the planner's 235 GB/s in the step.

On Flash Next with default 12-bit storage (`--bf16-storage auto`, SHA-916), plain decode at 4K context measured
31.47–31.78 ms per token (**31.5–31.8 tok/s**, mean 31.64) in six randomized pairs at `bde21be`, against 33.37–33.59 ms
with `--bf16-storage checkpoint` (measured: probes:SHA-916-decode-byte-budget/bf12-default/README.md; merged in PR #157).
In the 2027-01-02 final series at `28d236a` (SHA-914), plain decode at 128K context measured **30.53 tok/s** (1 clean run,
`gpu_shared: no` and `cpu_shared: no`, against vLLM's MTP-off 27.42 tok/s, 1.11×; measured:
probes:SHA-914-final-bench/results-28d236a.md). All 4K and 32K plain reruns in that series read `cpu_shared: yes` and
are not cited here (probes:SHA-914-final-bench/README.md).

### External bars: FlashInfer 0.7.7 on this GB10

Measured on spark-5 (GB10, cc 12.1, 48 SMs; FlashInfer 0.7.7, torch 2.13.0+cu130, cutlass-dsl 4.9.0, cuDNN 92000) at
Flash Next's dense shapes, each cell the fastest of the backends that run on cc 12.1 (`mm_fp4`: b12x, cutlass, cuDNN,
cute-dsl; `mm_mxfp8`: b12x, cutlass, cuDNN). Times are medians of `bench_gpu_time` (CUPTI) with a cold L2 and the
read flush, so they are comparable with sparkforge's (see "Measuring on GB10" in [../gb10.md](../gb10.md#measuring-on-gb10)
for the write-flush trap in older FlashInfer). GB/s counts weight, scale, activation and BF16 output bytes; at M = 1
the activation and output add 0.07% (MXFP8 `out`) to 1.2% (NVFP4 `ba`) to the weight and scale bytes that the "MB per launch" column above counts, 0.15% on NVFP4 `qkvz` and 0.6% on NVFP4 `down` (computed from the shapes; the harness byte counts for NVFP4 `qkvz`, `down` and `ba` match). Source: probes:SHA-1261-flashinfer-3170/results/summary-cold.md
and `results/fi-077/results.jsonl` (measured).

| FlashInfer shape (N × K) | sparkforge kernel, MXFP8, isolated | M | best NVFP4 W4A4: backend, µs, GB/s | best MXFP8: backend, µs, GB/s |
|---|---|---|---|---|
| `qkvz` 16,384 × 2,560 | `gemv_gdn_in_proj` (16,480 rows: `qkvz` plus `ba`), 174.0 µs, 250 GB/s | 1 | cute-dsl, 101.7, 232 | b12x, 188.3, 230 |
| | | 8 | cute-dsl, 102.5, 233 | b12x, 190.2, 229 |
| `out` 2,560 × 6,144 | `gemv_gdn_out_proj`, 235 GB/s; `gemv_qsa_o_proj`, 236 | 1 | cute-dsl, 39.6, 224 | b12x, 72.4, 224 |
| | | 8 | cute-dsl, 39.6, 225 | b12x, 72.4, 225 |
| `gu` 1,280 × 2,560 | `gemv_shared_gate_up`, 196 GB/s (213 before SHA-1341) | 1 | cute-dsl, 9.2, 202 | b12x, 16.0, 212 |
| | | 8 | cute-dsl, 9.3, 201 | b12x, 17.5, 195 |
| `down` 2,560 × 640 | `gemv_shared_down`, 165 GB/s (181 before SHA-1341) | 1 | cute-dsl, 5.2, 178 | b12x, 8.8, 193 |
| | | 8 | cute-dsl, 5.1, 188 | b12x, 9.0, 194 |
| `ba` 96 × 2,560 | (inside `gemv_gdn_in_proj`) | 1 | b12x, 5.9, 24 | none: every backend rejects N = 96 ("requires n >= 128 and k >= 128") |
| | | 8 | b12x, 5.8, 26 | none |

What to take from it:

- **On the two large MXFP8 shapes, FlashInfer's best MXFP8 is below sparkforge's isolated GEMV at M = 1; on the two
  small ones it is ahead** (measured, but with different benches): on `qkvz` FlashInfer reads 230 against sparkforge's
  250 GB/s (8% lower) and on `out` 224 against 235–236 (5% lower), but on `gu` 212 against 196 (8% higher) and on
  `down` 193 against 165 (17% higher). Until SHA-1341 this page called `gu` level, from a sparkforge time that was too
  low. The large MXFP8 GEMVs are not missing a FlashInfer bar; the small shapes are the open comparison.
- **NVFP4 W4A4 is faster in time because it reads fewer bytes, not because it streams faster.** The best NVFP4 cell
  reads 232 GB/s at `qkvz` and 224 at `out`, the same band as MXFP8. Unverified arithmetic: the same `qkvz` weights in
  NVFP4 are about 55% of the MXFP8 bytes (23.6 MB against 43.3 MB), which is the 101.7 against 188.3 µs.
- **M = 8 costs little for the best backend.** From M = 1 to 8 the best time grows by at most 2.2% on seven of the
  eight cells and by 9.6% on MXFP8 `gu` (16.0 to 17.5 µs). There was no M = 2..5 point.
- **`backend="auto"` is not the bar.** On SM121 `auto` runs cuDNN for NVFP4 and b12x for MXFP8 (`ba` has no MXFP8
  backend); it is 1.3–2.1× the best NVFP4 time on `ba`, `down`, `gu` and `out` at M ≤ 8
  (probes:SHA-1261-flashinfer-3170/results/policy-cold-fi-077.txt, measured).

Caveats that apply to every row:

- **Different inputs.** FlashInfer's `mm_fp4` and `mm_mxfp8` take FP4 and FP8 activations that were quantised before
  timing; sparkforge's GEMVs take BF16 activations. At M = 1 the activation is K bytes in FP8 against 2 × K in BF16, block scales not counted: 2,560
  against 5,120 bytes at K = 2,560, 6,144 against 12,288 at K = 6,144 and 640 against 1,280 at K = 640, so
  the bytes barely differ, but FlashInfer's time excludes the quantisation step.
- **One launch per shape.** FlashInfer's rows are a single GEMM with no fused epilogue; `gemv_gdn_in_proj` also runs the
  conv1d epilogue and covers `ba`.
- **Different benches.** sparkforge's `verify --bench` rotates at least 8 weight copies, after an L2 eviction since SHA-1341; FlashInfer's flush reads a
  buffer of twice the L2 before each launch. Both keep the weights out of L2, but nobody has timed the two kernels
  with the same method (the decision experiment under "Open questions").
- **One run per backend, clocks unlocked,** 30 iterations, the fastest of three or four backends per cell, so the
  best-of is mildly optimistic.

## What the measurements say

1. **Large GEMVs reach 89–96% of the peak in isolation and 87–91% in the graph.** The gap is 7–8 points for the two
   big fused projections (measured, table above). For `gemv_gdn_in_proj` the graph's 191 µs per launch equals a
   single cold Nsight Compute launch (191.5 µs), so the graph adds nothing there; `verify --bench`'s back-to-back
   launches read faster (174 µs) than either (measured: SHA-974, probes:SHA-916-decode-byte-budget/ncu-summary-b5efc54.txt).
   Treat `verify --bench` as optimistic for large GEMVs and confirm in a trace.
2. **Each GEMV is latency-bound on its own.** Nsight Compute shows `long_scoreboard` (warps waiting on global loads)
   as the top stall in every GEMV, memory throughput 10–15% of peak, and issue on 10.5–17.7% of cycles (measured:
   probes:SHA-916-decode-byte-budget/ncu-summary-b5efc54.txt for the stalls, probes:runs/2026-12-02-SHA-941-ncu-moe-down/summary.txt for the issue rate). More
   bytes in flight per SM is the lever, not fewer instructions. That has a limit: on `gemv_gdn_in_proj`, a block with 15 KB of
   loads in flight per SM read faster back to back than today's shape with about 64 KB (loads in flight are arithmetic
   from the code; the times are measured: SHA-974, "Tried").
3. **Shape decides the last 10%.** The bandwidth probe reads 262.7 GB/s with 1,024-thread CTAs that each stream a
   contiguous 16 KB chunk, and 230–233 GB/s with 256-thread CTAs over chunks of 64 KB or more. Persistent grid-stride
   loops stay at 234–240 GB/s whatever their loads in flight (measured: probes:SHA-916-decode-byte-budget/README.md
   §3). `gemv_lm_head` (256-thread CTAs, about 164 KB each) reads 234–238 GB/s, as the probe predicts for its shape. No
   sparkforge GEMV uses the 1,024-thread, 16 KB shape (code: `src/plan.rs`, `plan_gemv`, 8 warps per block). The nearest
   one tried, 960 threads and 15 KB, was faster alone and slower in the step (SHA-974, "Tried").
4. **Wave tails cost the small-N GEMVs about 8 points.** The two N = 2,560, K = 6,144 projections run 320 CTAs, 1.67
   waves on 48 SMs, and read 79–80% of the peak in the graph against 87–88% for the N = 13,952 and 16,480
   projections of the same format (measured: SHA-943's table from the SHA-916 profiles). That the tail is the cause is
   unverified; see open questions.
5. **Registers above 64 cut occupancy, and with it loads in flight.** 64 registers allow 4 CTAs of 256 threads per
   SM (67%), 80 allow 3 (50%) ([../gb10.md](../gb10.md#occupancy-by-register-count)). The NVFP4 expert GEMV dropped
   from 220 to 198 GB/s when it reached 68 registers and recovered at 55 (measured: PR #20).
6. **Precision guards cost bandwidth on small GEMVs.** Carrying every MXFP8 chunk in f64 cost the small GEMVs about
   20% (`gemv_shared_down` 187 → 150 GB/s); an f32 path with an f64 fallback cost about 5%; merging the cold paths gave
   183–185 GB/s (measured: PR #31). Keep rare-case handling off the hot loop.
7. **Below a few MB, the GEMV's own fill and drain dominate.** The 0.5 MB router GEMV reads 86 GB/s and the 1.7 MB
   shared down 165 GB/s (measured, new timer, [../bench-timing.md](../bench-timing.md)), while the probe's 2.62 MB launch reads 237.7 GB/s inside a graph
   (measured: probes:SHA-916-decode-byte-budget/README.md §3). Inference (unverified): small GEMVs lose to their
   structure (too few CTAs, a reduction at the end), not to the launch itself. Fusing them into a neighbour, as F9
   did for the shared expert, is the proven fix.
8. **Overlap with neighbours changes what a kernel costs in the graph.** With programmatic dependent launch (PDL) and
   an L2 prefetch of each CTA's weight rows before `griddepcontrol.wait`, the step fell 0.56 ms at 4K (1.7%), but part
   of each gain moved to the predecessor (`moe_mixed_down` +1.08 ms, `gdn_recurrence` +0.60 ms of critical-path time)
   (measured: probes:SHA-948-pdl/README.md; PDL merged in PR #89, `a91d498`). A kernel made faster in
   isolation can leave the step unchanged (see "Tried").
9. **Under PDL, waiting kernels must read step data with ordinary loads, not constant loads.** `const T* __restrict__`
   parameters and `__ldg` emit `ld.global.nc` (`LDG…CONSTANT`), which returned wrong data on a waiting kernel
   (`gemv_mtp_hc_up_m8`, 3 of 3 runs with `__restrict__` and PDL, bit-equal without either; measured:
   probes:SHA-1433-mtp-prefill/logs/up-pdl-matrix-2.log, [../gb10.md](../gb10.md#measuring-on-gb10)). Since SHA-1466
   (PR #244, `b5844d2`), every waiting kernel reads activations and other step-written buffers through plain pointers and
   plain loads while keeping `__restrict__`, `__ldcs` and `__ldg` for weights, scales and 12-bit tables (code:
   `tests/pdl_inputs.rs`; measured compiled code and 4K step check in "Tried").

## Tried, and what happened

| change | kernel | result | How known |
|---|---|---|---|
| Each warp owns 4, 2 or 1 output rows (the most that still gives at least 4 CTAs per SM of work), activation staged once per CTA in shared memory, `__ldcs` weight loads | BF16 `GEMV` | 235–251 GB/s across days; the dense model decodes at the planner ceiling | measured: PR #1, PR #26; code: `src/codegen.rs` `GEMV`, `src/plan.rs` `plan_gemv` |
| 1 row per warp against 2, 4 and 8 | MXFP8, 16,480 × 2,560 | 1 row per warp at least as fast, fewest registers | code: comment on `plan_gemv_mx8` in `src/plan.rs`, citing the PR #31 measurement |
| One row split over 5 warps: 6 rows and 960 threads a CTA, 15 KB of weights, one 16-byte load per thread; the row's first warp adds the five sums in the one-warp order, so the output bits are the same | MXFP8 `gemv_gdn_in_proj` | **Faster alone, slower in the step; dropped (SHA-974, PR #211).** Alone 164.2–164.6 against 171.0–171.7 µs; between copies of its neighbours 2.4–3.6 µs a launch faster. In the real 4K step **0.135 ms slower** (95%: 0.117 to 0.153; 703 blocks of four tokens, the kernel switched at random between tokens; today against itself 0.008 ms). An earlier run with brief CPU sharing read 0.134 ms slower. Same output ids. Cause unverified, see open questions | measured: probes:SHA-974-gdn-in-proj-shape/README.md, probes:runs/2026-12-28-SHA-974-step-ab2 (quiet GPU and CPU by the runner's log, see its NOTE.md) |
| 16, 24 or 32 warps a block, one row per warp (40 to 80 KB a CTA); also all 5 of a lane's loads issued before the math | same | Alone: 16 warps 1.0–2.1 µs faster, 24 and 32 warps 1.5–4.3 µs slower. Between its neighbours no shape saved more than 2.2 µs in a repeatable way, and the load order made no clear difference. Not tried in the step. CPU sharing was not recorded for these runs | measured: probes:SHA-974-gdn-in-proj-shape/README.md (`out1/`) |
| Timing with all-zero scale bytes | MXFP8 `gemv_gdn_in_proj` | 262–263 GB/s, **invalid**: zero scales took a rare fast path. 246–248 GB/s with real scales | measured: PR #31 |
| Weights expanded to BF16 and multiplied on `mma.sync m16n8k16` instead of CUDA cores, one kernel for 1 to 8 rows | MXFP8, the five Flash Next linears | M = 1 about level with the CUDA-core kernels in isolation (0.4–2.2% faster by median of three runs; `gdn_in_proj` was timed without its conv1d, so its 0.9% is not a like-for-like result). M = 1 re-timed 2026-12-31 against sparkforge `d6eb91f`: `gdn_out_proj` 64.6 → 64.3 µs, `gdn_in_proj` without conv1d 163.9 → 160.8, `qsa_in_proj` 139.0 → 143.0. Not built at that time (PR #263) because DFlash2 then defaulted to 5 drafts (M = 6), where the chained pass gain was within noise (0.15 ± 0.08 ms), whereas at M = 8 `gdn_out_proj` saved 1.10 ± 0.09 ms (48 launches) and `gdn_in_proj` with conv1d saved 0.38 ± 0.09 ms (table in [gemv-m2-5.md](gemv-m2-5.md), "Tried"). **Promoted to `Soon`** now that `--drafts auto` (SHA-1545, PR #265) is the default and verifies up to 7 drafts (M = 8) | measured: probes:SHA-1313-mxfp8-tc-gemv/README.md |
| f64 chunk sums → f32 with f64 fallback → cold paths merged | MXFP8 small GEMVs | 187 → 150 → 170–171 → 183–185 GB/s (`gemv_shared_down`) | measured: PR #31 |
| All loads of a 4-tile group issued before the math; scales as one word per lane plus shuffles | NVFP4 | 211–212 → 221–222 GB/s | measured: PR #20 |
| One global scale per tile instead of 4 per lane | NVFP4 | 68 → 55 registers, 198 → 220–221 GB/s | measured: PR #20 |
| Split K until about 20 warps per SM stream weights, deterministic last-CTA merge | NVFP4 | adopted; bitwise-reproducible replays | code: `plan_gemv_fp4`, `FP4_WARPS_PER_SM`; the 20-warp knee is FlashInfer's (published, see below) |
| PDL, every kernel waits first (phase 1) | whole decode graph | no gain claimed: within 0.3 ms of no PDL, opposite signs in two measurements | measured: probes:SHA-948-pdl/README.md |
| PDL with weight prefetch before the wait (phase 2) | whole decode graph | −0.56 ms per token at 4K untraced, −0.92 ms traced | measured: probes:SHA-948-pdl/README.md |
| One CTA per output row instead of a (41, 4) grid with a last-CTA merge | HC down (324 × 10,240 BF16) | isolated GEMV 247 vs 211 GB/s (`docs/kernels.md` Part 2), but the 4K step unchanged (33.39 vs 33.47 ms): its predecessors ran faster while its CTAs waited, and the window finished at the same time (probes:SHA-941-hc-down/README.md) | measured |
| `__launch_bounds__(320, 3)` to fit 3 CTAs per SM | same one-row HC down | 64 registers, no spills; the early start was not restored and the step unchanged, refuting the occupancy explanation | measured: probes:SHA-941-hc-down/README.md, follow-up |
| Waiting kernels read step data through plain pointers and ordinary loads (no `const T* __restrict__` or `__ldg` on step-written buffers; SHA-1466) | all PDL-waiting decode kernels | **Merged for correctness (PR #244, `b5844d2`).** Constant loads in waiting kernels fell from 2,260 to 1,587 across 146 kernels (widths 2–8), leaving weights, scales and 12-bit tables. 4K decode step: +0.030 ms per step on average across 5 clean randomized pairs (a 6th pair had `cpu_shared: yes` on its base run and is excluded; inconclusive, neither proving nor ruling out a small slowdown); `moe layer` +0.78 µs (−0.21 to +1.77) and `moe layer pdl` +1.81 µs (−0.35 to +3.97) over 40 processes | measured: probes:SHA-1466-pdl-step-inputs/README.md; code: `tests/pdl_inputs.rs` |
| Lossless 12-bit rows: a sign-and-mantissa byte and a 4-bit exponent code against a per-row base per weight, escapes in a side table, each weight's BF16 bits rebuilt in registers in the BF16 GEMV's lane ownership and order (the format idea is DGPP's bf12, github.com/HawkBearPig/dgpp, Apache-2.0, read at `ebb753ab`; the layout is sparkforge's) | BF16 `lm_head`, 248,320 × 2,560 | **Adopted; default (`--bf16-storage auto`) with 12-bit HC down (SHA-916, PRs #151, #153, #157).** Outputs bitwise equal to the BF16 GEMV. Isolated 3,892–3,902 µs against 5,142–5,147 µs (ratio 0.757–0.758 for 0.752 of the bytes). 4K step 32.00–32.11 ms against 33.37–33.56 ms: every one of six randomized pairs faster by 1.37–1.50 ms, same 256 output ids in all 12 runs. Combined with 12-bit HC down under default `auto` at `bde21be`: 31.47–31.78 ms against 33.37–33.59 ms (`checkpoint`), mean 1.86 ms faster over six pairs (p = 1/64), same 256 output ids | measured: probes:runs/2026-12-19-SHA-916-bf12-verify-flash-next-227c106-1, probes:runs/2026-12-20-SHA-916-bf12-b1-4096 to c6-4096 with probes:SHA-916-decode-byte-budget/bf12-step/order-bf12.json, probes:SHA-916-decode-byte-budget/bf12-default/README.md; code: `src/codegen.rs` `GEMV_BF12`, `src/bf12.rs` |
| Lossless 12-bit rows for `gemv_hc_up` (`spread` and `grouped` forms; SHA-1426) | BF16 `gemv_hc_up`, 10,240 × 320 | **Slower in all 45 PDL-chained rounds on real weights (0 of 45 faster); dropped (PR #216).** Mixer M = 1 lost 3.4–4.9 µs (`spread`) and up alone took 28.0–28.5 (`spread`) / 32.2–33.1 (`grouped`) against 25.1–25.2 µs BF16; details in [hyperconnection.md](hyperconnection.md) | measured: probes:SHA-1426-hc-up-bf12/README.md (`out2/`) |
| In `GEMV_BF12`, two steps of loads in flight per lane (8 loads with 4 rows per warp) instead of four (12 loads) | BF16 `lm_head` (12-bit) | Fewer registers (64 against 80) but slower in 4 of 4 alternating `verify` runs (3,989–4,053 against 3,884–3,953 µs); a standalone probe without the L2 prefetch and PDL entry could not tell them apart | measured: probes:SHA-916-decode-byte-budget/README.md §6 |
| In `GEMV_BF12`, each row's escape range read from the row table only when a lane meets an escape, instead of held in registers | same | 80 registers in place of 90 (3 CTAs per SM in place of 2 by the register budget), same time (3,850–3,905 against 3,890–3,961 µs, with one disturbed run) | measured: probes:SHA-916-decode-byte-budget/README.md §6 |
| One K tile per load group instead of four, so 6 blocks fit on an SM instead of 5 (40 registers instead of 48) | NVFP4 `gemv_lm_head_draft`, 248,320 × 2,560 | Adopted (SHA-781, PR #223), then replaced by groups of two (SHA-884), which take the same time at one row (1,420 against 1,425 µs, four 1,480, alternating launches: probes:SHA-781-draft-head/pair-2026-12-29.txt; `verify` 1,491 µs / 240 GB/s in probes:runs/2026-12-29-SHA-884-head4-pr-bench) and suit every width. In a prototype 1,479 → 1,427 µs. In `verify`, two separate runs: 1,602 µs with groups of four, 1,485 with one; unchanged kernels moved up to 3% between those runs | measured: probes:SHA-781-draft-head/shapes-2026-12-29.txt; probes:runs/2026-12-29-SHA-781-head4-existing-kernels-bench and `…-draft-head-bench` |
| K split in 2 or 4, 512- or 1,024-thread blocks, each row tile's K tiles stored together | same, prototype | no gain over the spread at one row; 1,024 threads match at one row and are 4 to 13 times slower at 4 and 7 in most forms | measured: probes:SHA-781-draft-head/shapes-2026-12-29.txt |
| The block scale searched among 8 E4M3 values for the least squared error, instead of taken from the block's largest value | the 4-bit `lm_head`'s contents | Adopted: same bytes and kernel. On 88 recorded DFlash2 drafts, 73 stay the same instead of 70 (an 8-bit head: 84), score error 0.197 instead of 0.217. The rows come from random target states, so read the shares as lower bounds | measured on the CPU: probes:SHA-781-draft-head/README.md |

## Published, not yet tried on GB10

Looked up 2026-12-02; each PR's title, date and quoted numbers were read from the PR itself that day, and TensorFold's
kernels from its source at `202e7e26a` with their commit messages. Numbers are the
authors', not re-run here. "On GB10 by its authors" means the authors report a DGX Spark measurement; it is still
"not yet tried on GB10" in sparkforge until a probe here reproduces it. Each is an idea to re-derive, not a setting to
copy.

| technique | source, license, date | reported result | what it would test here |
|---|---|---|---|
| Streaming W4A16 GEMV: one 16-byte weight load per lane straight into registers, no shared memory, no tensor cores; split K until about 20 warps per SM stream weights ("knee"), partials summed in a fixed order | FlashInfer PR #4038 (`GemvBf16Fp4Sm12x`, `_bf16_fp4_gemv_knee_split`), Apache-2.0, merged 2026-08-13 | On GB10 by its authors: ties vLLM's Marlin "at its bandwidth floor" on Qwen3.6-27B gate/up and down at M = 1. Bench method (from the PR text): median GPU time over CUDA-graph replays with a cold L2, FlashInfer autotuned against Marlin on the same GPU; the flush is not stated. **Flag: possibly a write flush.** The PR merged 2026-08-13, three months before FlashInfer's `bench_gpu_time` stopped flushing by writing (#9374; see "Measuring on GB10" in [../gb10.md](../gb10.md)). If it wrote, both kernels' times carry the writeback and the ratio is pulled toward 1.0, so "ties" could hide a win or a loss (unverified inference) | Already the design of sparkforge's NVFP4 GEMV (PR #20). The 20-warp knee was taken from it and never swept on GB10: sweep 12–32 warps per SM on the Flash Next expert gate/up shape |
| Launch with no cluster dimensions: a `cluster=[1,1,1]` launch went through the cluster work distributor, whose co-residency cap defeated occupancy tactics on SM12x | same PR #4038 | On SM12x by its authors | sparkforge launches with cudarc `LaunchConfig` (grid, block, shared memory) and no cluster attribute (code: `src/verify.rs` `cfg`, `src/engine/graph.rs`); check any future CuTe or cluster launch for this |
| BF16 skinny GEMM for M = 1..4 with M fully unrolled and per-shape plans (`block_size`, `outputs_per_block`, `k_unroll`, `vector_width`) chosen by measurement for `(12, 1)` only | vLLM PR #62956 (`SM121_SKINNY_GEMM_PLANS`), Apache-2.0, merged 2026-10-31 | On GB10 by its authors, CUDA graph, weights rotated out of L2: 238–283 GB/s at M = 1 against cuBLAS gemv's 162–176; 1.04–1.36× faster than cuBLAS at M = 2 and 4 | 283 GB/s is above the 262.6 GB/s probe peak: either a byte count that differs from ours, residual L2 reuse, or an access pattern the probe missed. Decision experiment: run their best plan's shape through `bwprobe`-style byte accounting on spark-5 |
| CUDA-core W4A16 GEMV, one warp per output row, 16, 28 or 32 warps per CTA (512–1,024 threads), one block scale per 16-element partial dot product | TensorRT-LLM PR #18739, Apache-2.0, open since 2026-09-04 | On GB10 by its authors: 1.32× over Marlin at 4096 → 2688 | Large CTAs agree with the probe's 1,024-thread finding (see "What the measurements say", item 3), but SHA-974's large block lost in the step ("Tried") |
| `prefetch.global.L2` of the next weights inside the GEMV, enabled only on GB10 | llama.cpp PR #26705 (`mmvq.cu`), MIT, merged 2026-09-07 | On GB10 by its authors: +4.81% median decode; slower on RTX 4090 and 5090. Their ncu shows `long_scoreboard` 1.5–2.3× higher on Spark than on the 5090 | sparkforge's L2 prefetch exists only before the PDL wait (merged in PR #89, SHA-948). An in-loop prefetch of the CTA's own later rows is untried: one-line change in `GEMV`, measured in the graph |
| Few-row GEMM for 2–24 activation columns: each weight read once, decoded into int8 MMA fragments, per-warp `cp.async` ring, weights prefetched to L2 first on Spark | llama.cpp PRs #31533 (merged 2026-11-12) and #32610 (NVFP4, merged 2026-12-02), MIT | On GB10 by its authors: the MMA few-row path only wins from 9 tokens for NVFP4 (from 8 with 4-bit activations); below that the vector kernel is as fast. Verify passes 1.13× faster at 12–24 tokens | Agrees with sparkforge's own GB10 measurements in SHA-979 and SHA-1313: tensor cores did not pay at M = 5–6 and won at M = 8 (see "Open questions") |
| Gathered-row W4A16 GEMV for a sparse draft `lm_head`: a half-warp per picked row, tokens the fastest grid axis so shared rows hit L2 | FlashInfer PR #9780, Apache-2.0, merged 2026-11-20 | On GB10 by its authors: 217 GB/s at M = 1 against 234 GB/s for a read-only reduction on the same GPU. Bench method: the PR does not say which run gave 217 GB/s. Its latency table uses CUDA graphs with inputs rotated to avoid L2 reuse (no flush); its `benchmarks/bench_gemv_bf16_fp4_gather.py` table, "L2 flushed per iteration", reads 209 GB/s at M = 1, and the FlashInfer build is not stated. Not flagged as a write-flush number: the PR merged 2026-11-20, a week after #9374, but the author's build is unknown | MTP and DFlash2 now use a dense 4-bit `lm_head` copy (`--draft-head`, PRs #223 and #241); relevant if a future sparse/truncated draft head is tried |
| One loader warp streams pre-packed weights into a shared-memory ring with `cp.async.bulk` and an `mbarrier`; the other warps run `mma.sync` with the weights as the 16-row operand, for 1–16 token rows | basetenlabs/deepseek-ultrafast `76766a9`, Elastic License 2.0 (ideas only, copy no code), studied 2026-11-20 (SHA-756 comment) | Datacenter Blackwell; tuned for 228 KB shared memory and about 300 CTAs | The bulk copy and the FP4 conversion were probed and work on GB10; speed was not measured. Whether a bulk-copy ring beats register loads at M = 2..5 |
| A TLX warp-specialized GEMV: one producer warp streams weight tiles into shared memory with TMA and an mbarrier, and consumer warps reduce them | Meta's TLX (`facebookexperimental/triton` `third_party/tlx`, MIT, announced 2026-11-10) | Datacenter Blackwell and Hopper only, by its authors. On GB10 (SHA-1007), TLX's TMA, mbarrier and warp-specialization code runs correctly, but its matrix multiply does not build. A warp-specialized kernel reported 255 registers per thread; at its 256-thread CTA that leaves room for one CTA per SM (unverified, and only for that CTA size: [../gb10.md](../gb10.md#triton-and-tlx-on-gb10)) | Speed was not measured. The one TMA measurement on GB10 is narrower: a per-row gather, 32 lanes copying 32 different rows, lost to register prefetch ([../gb10.md](../gb10.md#what-gb10-does-not-have)). A 2D TMA tile is untried, whether contiguous or strided (for example 16 rows of 128 B at a 256 B row stride, one copy), so no tile layout is preferred yet (unverified either way). Decision experiment on spark-5: a TLX TMA-producer GEMV on `gemv_gdn_in_proj`'s shape with contiguous tiles and with strided 2D tiles, each against `GEMV_MX8`'s register loads |
| Two weight stages held in registers, each loaded with 16-byte non-coherent loads and refilled as soon as it has been summed, instead of a `cp.async` shared-memory ring | TensorFold `202e7e26a` (github.com/ashhart/TensorFold, Apache-2.0), `zig/kernels/cuda/nvfp4_experts.cu` (`#if __CUDA_ARCH__ == 1210`), commit `5c592f40f`, 2026-11-19 | On GB10 by its authors: the shared-memory ring halved resident blocks on sm_121 and cost 1.8% end to end; the register ring was level with their main. Their EXL3 path reports +3.3% from 16-byte loads issued a step ahead (2026-11-18 study) | Our GEMVs load 16 bytes at a time and rely on unrolling for loads in flight; `gemv_gdn_in_proj` makes five such loads per lane per row (code: `GEMV`, `GEMV_MX8`), four before the math and then one (probes:SHA-974-gdn-in-proj-shape/README.md, "Variants"). SHA-974's split made one load per thread, a different design. An explicit two-stage register double buffer is untried; test it on `gemv_gdn_in_proj` in the real step |
| Work units dealt in equal waves: past one resident grid, only ceil(units / waves) warps run and the rest exit, so no wave is a short tail | TensorFold `202e7e26a` (github.com/ashhart/TensorFold, Apache-2.0), `nvfp4_expert_waves` in `nvfp4_experts.cu`, commit `0afe9dd51`, 2026-10-28 | On GB10 by its authors, routed-expert gate/up: −6% time at one row, −11% at four rows, −2% at five and eight | The same tail as our N = 2,560 projections (320 CTAs, 1.67 waves; SHA-943). Cheap to try in a grid-stride form; a split-K kernel must keep its merge order |
| L2 prefetch of the next layer's dense weights on a side stream while a collective runs, gated per model | TensorFold `202e7e26a` (github.com/ashhart/TensorFold, Apache-2.0), `zig/kernels/cuda/deepseek_v41/l2pf.cu` (DeepSeek only; not in its Flash Next path); measured in the 2026-11-18 study | +0.8–1.9% at TP = 2, +3–4% at TP = 3 on GLM; a loss on Qwen-27B and Nemotron | sparkforge has no collectives, but Flash Next's step has 0.87 ms of kernels that move almost no planned bytes (QSA attention and indexer, sampler; measured: probes:SHA-916-decode-byte-budget/budget-sha915-4096.md). Prefetching the next layer's weights during them is untried (unverified) |

Looked up 2026-12-28 for M = 1 GEMV block shapes on sm_120 and sm_121 since 2026-12-02 (SHA-974), read from the pull requests that day:

| technique | source, license, date | reported result | what it would test here |
|---|---|---|---|
| BF16 skinny-GEMM plans chosen per shape on GB10 | vLLM PR #71129, Apache-2.0, open since 2026-12-01 | On GB10 by its authors: 230–260 GB/s at M = 1 against cuBLAS's 150–175 | Points to blocks no bigger than ours: its plans nearest our shape (18,432 × 2,560 and 10,240 × 2,560) use a `block_size` of 64, and none goes above 256. Its authors also saw a gain alone turn into a loss: on Qwen3-8B, plans for 2 to 16 tokens were 7–11% faster alone but made end-to-end token latency 0.6% worse at 8 concurrent requests. Smaller blocks are untried here; judge them in the step |
| FP8 GEMV with one warp per output row, 4 warps a block, and a fixed-order K split for large layers | SGLang PR #57000, Apache-2.0, open since 2026-12-10 | RTX 5090, by its authors: 1–81% faster than CUTLASS at M = 1. SM 12.0 only | Smaller blocks than ours (4 warps). Untried here; judge it in the step, not alone |
| FP8 `m16n8k32` tensor-core GEMM for 1 to 8 rows, 16 output columns a warp, only the weight tile in shared memory | FlashInfer PR #11363, Apache-2.0, open since 2026-12-26 | RTX 5070 Laptop, by its authors: 116 against 200 µs at 2,688 × 10,304, M = 1 | Not for this kernel: it needs FP8 activations, which changes the model's math |

Looked up 2026-12-29 for a 4-bit `lm_head` read only by drafts (SHA-781; kernels from 2026-12-27, draft heads over all
dates), read from the pull requests that day:

| technique | source, license, date | reported result | what it would test here |
|---|---|---|---|
| A draft-only NVFP4 copy of the target's `lm_head`, quantized at load, weight-only on the W4A16 kernel; the target still checks with its own head | vLLM PR #59973, Apache-2.0, merged 2026-10-15; PR #67236 makes it the default for MTP on GB10, open since 2026-11-12 | On GB10 by its authors, Flash Next with MTP at 3 drafts: 39.4 → 46.5 tok/s (#59973); 39.76 → 45.90 tok/s with 2.668 → 2.636 tokens accepted per pass (#67236, 409 requests) | Merged and measured in sparkforge as `--mtp-draft-head` (default on, SHA-1484, PR #241): on the 8 fleet A/B prompts at `55547ff`, `--mtp 4` went from 42.59 to 49.52 tok/s (75.3 → 64.6 ms a round) with 3.004 vs 3.010 tokens a round and identical greedy output ids (measured: probes:SHA-1484-mtp-draft-head, `docs/performance.md` §1) |
| The same copy for DFlash2 | vLLM PR #71743, Apache-2.0, open since 2026-12-04 (Jetson Thor); SGLang PR #56441, Apache-2.0, open since 2026-12-08 (GB10) | Thor, Qwen3.8-27B: +5.5% with 3.85 → 3.83 accepted, and nothing from FP8. GB10, Qwen4-35B-A3B: 4.276 → 4.252 accepted | Merged and measured in sparkforge (`generate --drafter`, SHA-884): at 7 drafts on the 8 fleet A/B prompts, the 4-bit head took 878 rounds against 869 with the full head (~1% more) at 65.3 against 67.8 ms a round, netting 61.6 against 60.2 tok/s with identical greedy output ids (measured: probes:SHA-884-generate/logs, `docs/performance.md` §1) |
| Marlin W4A16 at the head's shape | SGLang PR #56441 | On GB10 by its authors, CUDA graph, 248,320 × 2,048 (286 MB): 1.275 ms at M = 1 (224 GB/s), 1.301 ms at M = 8; the BF16 head 5.815 and 4.400 ms | The bar for `gemv_lm_head_draft`: at 248,320 × 2,560 (357.6 MB) the same rate is 1.60 ms |

Looked up 2026-12-18 for smaller storage of BF16 decode weights (SHA-916), read from the sources that day:

| technique | source, license, date | reported result | what it would test here |
|---|---|---|---|
| FP8 (MXFP8-style) `lm_head` in place of BF16 | DGPP's "FP8 dense" rows (github.com/HawkBearPig/dgpp, Apache-2.0); a community TensorFold recipe for Qwen4-35B reporting 99.23% greedy agreement with an MXFP8 head | Half the head's bytes; lossy | Tracked as **SHA-976 (`Soon`)**: whether lossy MXFP8 storage for BF16 decode weights passes `sparkforge gate` on Flash Next. The gate (PR #133) and Flash Next golden checks against Hugging Face (SHA-1225, PRs #239, #243) are now merged; still needs a load-time quantizer or requantized checkpoint and a gate run (unverified here) |
| PRQ: weights regenerated from a per-block seed, 1–3 bits a weight | FlashInfer PRs #10554 and #10683, Apache-2.0 | By its authors, on datacenter GPUs | Nothing for this checkpoint: it needs a PRQ-trained model. Listed so it is not looked up again |

## Open questions

- **Do the other BF16 decode matrices keep the 12-bit gain?** The HyperConnection mixers (1,283 MB per token), routers
  (126 MB) and PLE projections (66 MB) fit the 12-bit form on Flash Next `6909a5be` (0 raw rows, at most 29 escapes
  in a row; measured: probes:SHA-916-decode-byte-budget/README.md §4), which would take about 360 MB more off the
  step.
  - **Answered for HyperConnection down, 2026-12-21: yes (merged, default since 2026-12-22, SHA-916 PRs #153, #157).**
    `HC_DOWN_BF12` (sparkforge `8ebe170`) is bitwise equal to the BF16 down kernel and took the 4K step from
    32.00–32.13 to 31.44–31.67 ms, every one of six randomized pairs faster (mean 0.499 ms, p = 1/64) (measured:
    probes:SHA-916-decode-byte-budget/bf12-hcdown/README.md; details in [hyperconnection.md](hyperconnection.md), "Tried").
    Under the default `--bf16-storage auto` (`bde21be`), `lm_head` and HC down together cut the 4K step by 1.86 ms mean
    across six pairs (31.47–31.78 vs 33.37–33.59 ms; measured: probes:SHA-916-decode-byte-budget/bf12-default/README.md).
  - **Answered for HyperConnection up, 2026-12-28: no in the two forms tried (dropped, SHA-1426, PR #216).** Both
    `spread` and `grouped` were slower in all 45 PDL-chained rounds on real weights (−3.4 to −4.9 µs per mixer for
    `spread`; measured: probes:SHA-1426-hc-up-bf12/README.md `out2/`, details in [hyperconnection.md](hyperconnection.md)).
  - **Still open for the routers (126 MB) and PLE (66 MB)** (unverified; not timed in 12 bits). Lossy MXFP8 storage for
    BF16 weights (**SHA-976**, `Soon`, below) is a larger byte lever on `lm_head` and the HC matrices.

- **Can lossy MXFP8 storage cut BF16 decode weight bytes further? (Open, SHA-976, `Soon`.)** With lossless 12-bit
  storage merged for `lm_head` and HC down (SHA-916) and dropped for HC up (SHA-1426), halving BF16 weights to MXFP8
  would cut `lm_head` from 955.5 MB (12-bit) to about 656 MB and the HC mixers from 1,123 MB (12-bit down + BF16 up) to
  about 662 MB (unverified arithmetic; see [hyperconnection.md](hyperconnection.md), "Open questions"). The correctness
  prerequisite is now in place: `sparkforge gate` (SHA-773, PR #133) and Flash Next's decode golden checks against
  Hugging Face (SHA-1225, PRs #239, #243) are merged. Decision experiment (SHA-976): quantize the candidate BF16
  matrices to MXFP8, require a `sparkforge gate` PASS on both Flash Next prompt sets before building kernels, then judge
  the step gain in randomized 4K pairs.

- **Does the probe's best shape carry over to a GEMV?** **Answered 2026-12-28 for the nearest shape that holds whole rows, not for the
  exact one: alone yes, in the step no (dropped, SHA-974, PR #211; "Tried").** At K = 2,560 a row is five 16-byte loads for each of 32 lanes, so
  1,024 threads with one load each would hold 6.4 rows; 6 rows make 960 threads and 15 KB (arithmetic from the code). That
  block took `gemv_gdn_in_proj` from 253 to 265 GB/s back to back and made the decode step 0.13 ms slower. The exact 1,024-thread, 16 KB block is untried as a GEMV: it would have to split a row between blocks. Two other
  questions remain, both unverified:
  - **Why does the step lose?** A guess: with programmatic launch, today's 256-thread blocks can start in the room the kernel
    before leaves, and a 960-thread block must wait for most of an SM. Decision experiment: one Nsight Systems node trace
    of probes:SHA-974-gdn-in-proj-shape/step/interleave.patch, comparing the start and end of `gemv_hc_up`, the GEMV and
    `gdn_recurrence` between the arms (stops the lane).
  - **Why does a 16 KB chunk read faster alone?** Not extra DRAM bytes (both kernels fill 43.7 MB), and at most a small part is
    threads drifting apart (a barrier between loads moved an 80 KB chunk from 245 to 247 GB/s; 16 KB reads 254–257)
    (measured: probes:SHA-974-gdn-in-proj-shape/README.md).
- **Is FlashInfer's b12x `mm_mxfp8` really about 8% below `gemv_gdn_in_proj` at M = 1, or is that the benches?** The
  table above puts b12x at 230 GB/s on `qkvz` (16,384 rows) and sparkforge at 250 GB/s at main `835712a`
  (probes:runs/progression.md; 244–256 across the bench sessions in probes:runs/pr-bench-lines.md) on 16,480 rows, but
  each number comes from its own bench. Decision
  experiment (SHA-1267): in one spark-5 session, time both kernels under both methods, FlashInfer's `bench_gpu_time`
  (read flush, CUPTI) around sparkforge's launch and sparkforge's rotation of 8 weight copies around
  `mm_mxfp8(backend="b12x")`, at N = 16,384 and 16,480, K = 2,560, M = 1, counting weight plus scale bytes, three repeats
  each. The result is r, the bandwidth ratio sparkforge ÷ b12x (GB/s counting weight plus scale bytes; above 1 means
  sparkforge is faster), within each method, with a tolerance of ±5% (chosen to span the 244–256 GB/s spread of
  sparkforge's own sessions, not derived). It decides which kernel is faster under a shared method in this session and
  does not say why the earlier numbers differed. When both methods and all three repeats agree: r above 1.05 (for
  example 1.10) means sparkforge is ahead and the comparison moves to the two shapes where FlashInfer is ahead,
  `shared_down` (165 against 193 GB/s) and `shared_gate_up` (196 against 212); r between 0.95 and 1.05 (for example 1.00) means the two are level, so b12x has no gap on
  this shape for sparkforge to close; r below 0.95 (for example 0.90) means b12x is faster under the same method, and the
  next step is to capture b12x's kernel for this shape under Nsight Compute (tile, CTAs per SM, registers, memory
  instructions) before looking at `shared_down`. If the two methods disagree, or a repeat moves r across 0.95 or 1.05,
  the method matters and the question stays open until the repeats agree.
- **Is the N = 2,560 gap the wave tail? (Open, SHA-943.)** Decision experiment (SHA-943): pick split-K and rows per CTA so the grid is a
  whole number of waves (48 SMs × resident CTAs), or persistent CTAs, and measure the grid change before PDL.
- **Why do `verify --bench`, a cold Nsight Compute launch and the graph disagree? (Open, SHA-943.)** `gemv_qsa_in_proj` reads 147.8 µs
  in the bench, 160 µs per launch in the graph and 192 µs in Nsight Compute's first launch (measured: baseline run,
  budget, ncu summary). Owned by SHA-943.
- **At what M does a verify GEMV stop being bandwidth-bound, and when do tensor cores win?** **Answered on GB10 (SHA-979,
  SHA-1432, SHA-1313; full tables in [gemv-m2-5.md](gemv-m2-5.md)).** On CUDA cores, BF16 `lm_head` holds its M = 1 rate
  to M = 8 (100–104% under BF16 and 12-bit storage; measured: probes:runs/2026-12-24-SHA-979-widths-merged-auto), and
  after SHA-1432 (PR #235) the MXFP8 projections hold 89–98% of their M = 1 rate at M = 8 (measured:
  probes:SHA-1432-verify-width/results/spark-5-2026-12-29/). Against those CUDA-core kernels in a 48-layer chained pass
  (SHA-1313, stage 3), BF16 tensor cores (`mma.sync m16n8k16`) saved nothing above noise at M = 5–6 (`gdn_out_proj`
  0.15 ± 0.08 ms at M = 6), matching llama.cpp's published GB10 crossover near 8–9 rows, and won at M = 8 (`gdn_out_proj`
  1.10 ± 0.09 ms, `gdn_in_proj` with conv1d 0.38 ± 0.09 ms over 48 launches; measured:
  probes:SHA-1313-mxfp8-tc-gemv/README.md). **Still open (SHA-1313, promoted to `Soon`):** now that `--drafts auto`
  (SHA-1545, PR #265) is the default and verifies up to 7 drafts (M = 8) on high-confidence rounds, measure the share of
  rounds at M = 7–8 and time M = 1 and M = 7 in the chained pass before deciding whether to adopt the tensor-core kernel.
- **How much of each kernel's graph time is its neighbours'?** Rank by overlap windows, not single kernels
  (probes:SHA-977-window-ranking/README.md): the windowed view showed the HC down change at under 18 µs per step where
  the single-kernel view showed +1,083 µs.

## Measuring a GEMV on GB10

1. `cargo run --release --features cuda -- verify <config> --bench` on spark-5. Weights must rotate over enough copies
   that none stays in L2 (at least 8 copies of a 43.5 MB matrix; 2 copies, what a 3 × L2 rule gives, was not enough),
   and quantised formats must time real scale bytes.
2. Read a same-session reference (the Llama `gemv_lm_head`) before comparing with an older number.
3. Save the run with `tools/save-run.sh <ticket> <label> -- verify <config> --bench` from a sparkforge checkout synced
   by `tools/spark-sync.sh`, and cite only runs whose `env.txt` records `gpu_shared: no` and `cpu_shared: no`.
4. Confirm in the decode graph: `PROFILE=nsys` on a `generate` run, then `byte_budget.py` (per kernel) and
   `window_rank.py` (per overlap window) from sparkforge-probes; for step comparisons of two kernels with identical
   output bits, interleave four captured graphs inside one run as in SHA-974 ([../README.md](../README.md), "Reading
   the numbers"). A full-model run stops the spark-5 Flash Next lane (`:8112`); ask the user before every stop.
5. For stalls and bytes, Nsight Compute on `verify`'s launch of the kernel, as root (see
   [../gb10.md](../gb10.md#measuring-on-gb10)).
