<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# Playbook: decode GEMVs for 2 to 5 token rows (MTP verify)

Last checked: 2027-01-02 (no new search of published work; reconciled to sparkforge `HEAD` `7b36968`: SHA-1545 `--drafts auto` merged in PR #265, SHA-914 final end-to-end speculative numbers at `28d236a`, SHA-1315 multi-row verify QSA attention PR #247, SHA-1433 cache-only MTP prefill PR #240, and SHA-1313 promoted to `Soon` with SHA-1636 auditing the M = 7/8 round share).
Tensor-core MXFP8 GEMVs re-timed at every width and in the chained pass 2026-12-31 (SHA-1313, sparkforge `d6eb91f`; no new search of published work).
MTP at 2, 3 and 4 drafts added 2026-12-30 from SHA-884's runs (sparkforge `f9eb3e1`; no new search of published work).
MTP rounds with the 4-bit draft head added 2026-12-30 from SHA-1484's runs (sparkforge `55547ff`; no new search of published work).
MTP round rows added 2026-12-29 from SHA-775's runs (sparkforge `410a89b` and `510ed78`; no new search of published work).
Earlier checks: 2026-12-29 (the width kernels at M = 2..8 made faster, SHA-1432, at sparkforge `48e8646`; no new search of published work; the
same day: a 4-bit `lm_head` for drafts, SHA-781, on its branch over sparkforge `b68af51`; pull requests from
2026-12-27 looked up, no newer few-row NVFP4 GEMV found for sm_121); before that 2026-12-28 (the HC down width kernels split in two, SHA-1336, on its branch over sparkforge `ddcbba7`; no new search
of published work; before that 2026-12-27: SHA-775's planning check at sparkforge `8f9d730` added "Which k?" below; a BF16 tensor-core MXFP8 GEMV measured against sparkforge `04ed560` in SHA-1313, published
work looked up for 2026-12-18 to 2026-12-27; the 12-bit HC down width kernel re-timed after its merge, sparkforge
`2bb62e4`; runs on spark-5 that day; before that 2026-12-25: the SHA-1322 branch at `1771199`, runs on spark-5 that day; before that
2026-12-24: sparkforge SHA-979 branch at `850c42e` with main `0aec3f1` merged in, runs on spark-5 that day; before that 2026-12-21 at `66d0bb4`, and 2026-12-18 at
`07e3122`, Linear SHA-979 and SHA-775; published work looked up 2026-12-02 and
again for FlashInfer v0.7.7 in SHA-1194, its GB10 numbers added 2026-12-16 in SHA-1267, and once more on 2026-12-18
for 2026-12-10 to 2026-12-18 in SHA-979's planning check, which found nothing new for this kernel class). Labels and source names are defined in [../README.md](../README.md);
hardware numbers are in [../gb10.md](../gb10.md); routing statistics are in
[../moe-routing-flash-next.md](../moe-routing-flash-next.md).

**Scope:** `Y = W X` for one weight matrix and M = 2 to 8 activation rows, the shape of a speculative verify pass:
M = 2 to 5 for MTP (`k = 1..4` drafted tokens plus one, SHA-775) and M = 2 to 8 for DFlash2 (`generate --drafter`,
SHA-884; since SHA-1545 PR #265, `--drafts auto` chooses 2, 4, 6 or 7 drafts per round, verifying M = 3, 5, 7 or 8
rows). It covers every GEMV class the Flash Next decode step uses: BF16 (`lm_head`, `moe_router`, the PLE projections),
MXFP8 (the GDN and QSA input and output projections, the shared expert), dense NVFP4, the grouped NVFP4 routed experts
inside the fused MoE layer, and the HyperConnection mixer GEMVs. The M = 1 kernels and their numbers are in
[gemv-m1.md](gemv-m1.md) and [moe-grouped-gemv.md](moe-grouped-gemv.md). MTP's drafts run at M = 1 (SHA-775) and belong
to those pages; DFlash2 projects all its drafts at once, so its head runs at M = 2 to 8 (SHA-884,
[dflash2-drafter.md](dflash2-drafter.md)). The non-GEMV verify kernels live in their own playbooks: `gdn_recurrence_m<M>`
(SHA-1432, SHA-1493) in [gdn-recurrence.md](gdn-recurrence.md), `qsa_sparse_attention_rows` (SHA-1315, PR #247) in
[qsa-attention.md](qsa-attention.md), and the PLE gather in [ple.md](ple.md).

## What is built today

**Width variants for M = 2..8 of every Flash Next decode GEMV class, behind `--verify-rows`** (code: merged in PR #160
for SHA-979, with follow-ups in SHA-1322, SHA-1336 PR #205, and SHA-1432 PR #235; `plan_gemv_width`,
`plan_moe_router_width` and `plan_moe_mixed_width` in `src/plan.rs`, `width_kernels` in `src/codegen.rs`). Both
`generate --mtp` (SHA-775) and `generate --drafter` (SHA-884, PR #258) run them on `main`, with `gdn_recurrence_m<M>`
(SHA-1493, PR #250) and `qsa_sparse_attention_rows` (SHA-1315, PR #247) included in the verify pass (code:
`src/engine/verify_pass.rs`). Since SHA-1545 (PR #265), `generate --drafter` defaults to `--drafts auto`, choosing 2, 4,
6 or 7 drafts each round from the drafter's confidence and replaying the matching M = 3, 5, 7 or 8 verify graph (code:
`src/speculation.rs`, `src/engine/block_drafter.rs`). With no `--verify-rows` the plan, source and cache key are
byte-identical to a build without the option (code: tests `no_widths_plans_and_generates_what_main_did`,
`widths_leave_every_m1_kernel_unchanged`).

- **BF16 and MXFP8** (`gemv_<linear>_m<M>`): the M = 1 kernel's per-row chain with `acc[RPW][M]`, each weight chunk
  loaded once for all rows. BF16 variants stage all M activation rows in shared memory; an MXFP8 variant reads x
  through L1/L2 instead where staging would fit fewer than 3 CTAs per SM (K = 6,144 at M ≥ 3, K = 2,560 at M ≥ 7;
  design D4 of `add-small-batch-decode-gemv`). Rows per warp: the first of 4, 2, 1 that
  meets the M = 1 grid rule with RPW × M ≤ 16 (MXFP8 keeps 1). The 12-bit `lm_head` then drops to 2 rows per warp
  where 4 would cost a CTA per SM by its nvcc register count (design D8 fallback). **Since SHA-1432** an MXFP8 variant sums
  in f32 and redoes a warp's rows with the f64-capable helper only if some chunk needed it, so the bits are unchanged. Where K is
  4,096 or more and whole staging fits fewer than 3 CTAs per SM (`gdn_out_proj` and `qsa_o_proj` from M = 3), a CTA takes 64
  output rows, 16 warps of 4, with x staged 512 columns at a time.
- **`gemv_gdn_in_proj_m<M>`** runs the conv1d epilogue token by token and writes M per-token state blocks (layout
  posted on SHA-775).
- **Dense NVFP4** keeps its M = 1 launch and K splits; **HyperConnection** keeps one CTA per down row or one warp per
  up output, M tokens each. Under the default `--bf16-storage auto` (SHA-916) Flash Next's two HC down linears are
  stored in 12 bits, and their width variants read that form (SHA-1322): the 12-bit fill of the one `HC_DOWN_ROWS`
  template decodes each weight once per launch, before the PDL wait, then runs the BF16 width kernel's per-token
  body. `--bf16-storage checkpoint` generates the BF16 fill. Since SHA-1336 both run behind `hc_down_pre_m<M>`, which
  combines and normalizes each token once for all rows; an engine must launch it before either width down.
- **GDN recurrence**: `gdn_recurrence_m<M>` runs the pass's M tokens in one launch and logs their updates, SHA-1432 and
  shipped in `generate --mtp` / `--drafter` in SHA-1493 PR #250 ([gdn-recurrence.md](gdn-recurrence.md#what-mtp-needs-sha-775)).
- **QSA sparse attention**: `qsa_sparse_attention_rows` runs all M verify rows in one tensor-core launch (`grid.z = rows`,
  up to the plan's widest verify width; SHA-1315, PR #247; code: `src/codegen.rs`, `src/engine/verify_pass.rs`,
  [qsa-attention.md](qsa-attention.md)).
- **MTP prompt prefill**: `gemm_mtp_fc` and `gemm_mtp_qsa_in_proj` fill the MTP layer's four caches in 2,048-position
  blocks and stop at the last cache write instead of running the full layer 8 positions at a time (SHA-1433, PR #240;
  code: `src/engine/mtp_blocks.rs`).
- **MoE**: `moe_router_m<M>` writes ids, weights and the ascending distinct-expert list; `moe_mixed_gate_up_m<M>` and
  `moe_mixed_down_m<M>` run on a fixed grid sized for U_max = min(M × 10, 512) groups, idle groups exiting.
- **Every row of every width is bitwise the M = 1 kernel's row** on spark-5, for distinct rows and for all rows equal
  (measured: probes:runs/2026-12-21-SHA-979-widths-all-fix, `-widths-bf12-fix`, `-widths-inkling`).

The only multi-row matrix kernel before SHA-979 was the BF16 prefill GEMM (`mma.sync m16n8k16`), whose tiles are at
least 64 rows tall; it has not been timed at small M.

## The limit

**Dense weights cost the same bytes at M = 5 as at M = 1**, if each weight is read once for all rows; only the
activations and outputs grow, by kilobytes (for example `gemv_gdn_in_proj`'s output is 16,480 × 5 × 2 B = 165 KB at
M = 5) (unverified arithmetic from the shapes in [gemv-m1.md](gemv-m1.md)). SHA-979's done-when states the same
target: bytes per step close to the M = 1 bytes for dense weights.

**Routed-expert bytes grow with U**, the number of distinct experts a layer touches across the M tokens. Measured on
greedy Flash Next, U is 33.3 at M = 5 (sparkforge) and 34.6 (gb10-kernel-lab's vLLM routes), against 10 at M = 1 and
48.1 for independent uniform routing (measured: [../moe-routing-flash-next.md](../moe-routing-flash-next.md)). With
the planner's 132.7 MB per expert across 48 layers, a verify step at U = 33 reads about 10.4 GB against 7.34 GB for one
token (unverified arithmetic in probes:SHA-979-expert-overlap/README.md). At the 262.6 GB/s peak that is a floor of
about 39.6 ms against 27.9 ms for a plain step (unverified arithmetic). GDN state snapshots for rollback add up to
0.45 GB of writes per step (unverified estimate in SHA-775; code: superseded on `main` by `gdn_recurrence_m<M>`'s
log-and-fold updates in SHA-1432 / SHA-1493, 49,344 B per token per layer — about 8.9 MB at M = 5 over 36 layers,
shrinking the verify arena from 0.71 to 0.20 GiB).

**Compute is far from the ridge on paper.** The ridge points against 262.6 GB/s are about 474 FLOP per byte for BF16
`mma.sync`, 948 for FP8, 1,896 for NVFP4 and about 107 for FP32 FMA on CUDA cores (unverified arithmetic from the
measured peaks in [../gb10.md](../gb10.md#compute-peaks)). A GEMV with M rows does 2M
FLOP per weight element, so per weight byte: BF16 (2 B per element) M, MXFP8 (1 + 1/32 B) about 1.94 M, NVFP4
(0.5 + 1/16 B) about 3.56 M. At M = 5 that is 5, 9.7 and 17.8 FLOP per byte, at least 6.0 times below even the
CUDA-core ridge (unverified arithmetic).

The FLOP ratio is not what decides it; instruction issue, registers and shared memory are. An estimate of the issue
load (unverified arithmetic, inputs from [../gb10.md](../gb10.md)): 262.6 GB/s over 48 SMs at 2.53 GHz is 2.16 weight
bytes per SM per cycle, so at M = 5 the multiply-adds alone are 5.4 (BF16), 10.5 (MXFP8) and 19.2 (NVFP4) FP32 FMAs
per SM per cycle, against 128 FP32 lanes per SM (an unmeasured spec figure). At M = 1 the GEMVs issue on 10.5–17.7% of
cycles (measured: probes:runs/2026-12-02-SHA-941-ncu-moe-down/summary.txt). If the loads, conversions and scale
multiplies are shared across rows and only the multiply-adds and the final reductions scale with M, M = 5 adds at most
about 15 points of issue for NVFP4 and less for the others, and stays bandwidth-bound on CUDA cores. That rests on
two things nobody has checked: that the per-element dequantisation is shared across rows, and that the extra
accumulators do not push the kernel past 64 registers (see "Design constraints").

## Current best on GB10

**End-to-end speculative decode on `main` (2027-01-02, spark-5, CUDA 13.0.88, driver 580.178.04, sparkforge `28d236a`,
SHA-914 final series; all cited runs `gpu_shared: no` and `cpu_shared: no`; measured:
probes:SHA-914-final-bench/results-28d236a.md, probes:runs/2027-01-02-SHA-914-final-*).** With `generate --drafter`
and `--drafts auto` (default since SHA-1545, PR #265; chooses 2, 4, 6 or 7 drafts per round, verifying M = 3, 5, 7 or 8
rows from an 8-row block with the 4-bit draft head, greedy, 384 tokens):

| workload | sparkforge (`--drafts auto`), tok/s | vLLM + b12x DFlash2 (7 drafts), tok/s | ratio | ms a round, sparkforge / vLLM | How known |
|---|---|---|---|---|---|
| 8 fleet A/B prompts, mean (range) | **70.02** (46.5 to 94.5; 3.462 tok/round) | 60.91 (2026-12-18; 3.598 tok/round) | 1.15× | – | measured: probes:SHA-914-final-bench/results-28d236a.md |
| 6 real 4K and 16K tasks, mean (`code`, `math`, `prose` at 4K and 16K) | **68.94** (44.0 to 97.3) | 60.82 (34.9 to 91.6) | 1.13× (1.05× to 1.37×) | 51.2–64.9 / 69.9–72.5 | measured: same |

- **What `--drafts auto` added over a fixed 5 drafts (SHA-1545, PR #265, 2027-01-01, sparkforge `5227b5e`, all cited runs
  `gpu_shared: no` and `cpu_shared: no`; measured: probes:SHA-1545-draft-scores/README.md,
  probes:runs/2027-01-01-SHA-1545-gen-*):** **+7.8%** on the 6 short prompts with clean pairs (74.45 vs 69.08 tok/s; the
  two chat prompts had `cpu_shared: yes` and are excluded) and **+10.3%** on the 6 long tasks in one load (69.69 vs
  63.19 tok/s for 5 drafts, 64.05 for the best fixed count of 6; mean round 57.40 vs 59.63 ms, fixed counts run through
  auto's graphs). Every output equals plain decode's.
- **Comparison limits:** vLLM's rate is measured over HTTP and sparkforge's in process (unmeasured advantage to
  sparkforge). Repeated-passage speculative speeds are **not** cited for either engine: answers end after 30 to 45
  tokens and repeat or loop (measured: probes:SHA-914-final-bench/results-28d236a.md).
- **Non-GEMV verify & MTP prefill milestones on `main` (measured):**
  - **5-row verify QSA attention in one launch (SHA-1315, PR #247, 2026-12-30):** `qsa_sparse_attention_rows` takes
    **43.1 µs** added per layer at 4K against **178.1 µs** for 5 one-row launches (~1.6 ms saved per round over 12
    layers; isolated 31.7 µs at `b941c96`; measured: probes:runs/2026-12-30-SHA-1315-cycle2-verify-bench-2337Z,
    probes:runs/2026-12-30-SHA-1315-nsys-mtp4-4k-branch, `-s2-base`; [qsa-attention.md](qsa-attention.md)).
  - **Cache-only MTP prefill in 2,048-position blocks (SHA-1433, PR #240, 2026-12-30):** MTP prompt setup dropped from
    **4,522.7 ms to 53.7–54.1 ms** at 16K (+2.5% over plain TTFT) and from **1,120.0 ms to 13.5–14.3 ms** at 4K (+2.7%)
    (measured at `2f4c448`, `gpu_shared: no` and `cpu_shared: no`: probes:runs/2026-12-30-SHA-1433-final-*,
    probes:SHA-1433-mtp-prefill/summary-final.txt).

**Historical M = 1 baseline before SHA-979 (2026-12-01, sparkforge `b5efc54`).** All seven kernel classes below now have
M = 2..8 variants merged on `main` (the M = 2..8 measurements follow immediately below); this table is kept as the
pre-SHA-979 M = 1 reference. Graph numbers are the node-level trace at position 4096, sparkforge `b5efc54` (measured:
probes:runs/2026-12-01-SHA-915-nsys-node-4096, joined with planned bytes in
probes:SHA-916-decode-byte-budget/budget-sha915-4096.md; percentages recomputed against 262.6 GB/s).

| kernel | format | MB per step at M = 1 | M = 1 in graph, GB/s (%) | M = 2..5 variant | How known |
|---|---|---|---|---|---|
| `gemv_gdn_in_proj` | MXFP8 | 1,573.6 | 229 (87%) | none | measured; code |
| `gemv_lm_head` | BF16 | 1,271.4 | 238 (91%) | none | measured; code |
| `moe_mixed_gate_up`, `moe_mixed_down` (routed NVFP4 + shared MXFP8) | NVFP4 + MXFP8 | 1,046.9 + 523.7 at 10 experts; grows with U | 210 (80%), 206 (78%) | none | measured; code |
| `gemv_hc_down_inject`, `gemv_hc_up`, `gemv_hc_down_final` | BF16 | 640.9 + 635.7 + 6.6 | 198 (75%), 224 (85%), 190 (72%) | none | measured; code |
| `gemv_gdn_out_proj`, `gemv_qsa_in_proj`, `gemv_qsa_o_proj` | MXFP8 | 583.9 + 442.0 + 194.6 | 208 (79%), 230 (88%), 211 (80%) | none | measured; code |
| `moe_router` | BF16 | 125.8 | 154 (59%) | none | measured; code |
| `gemv_ple_key_proj`, `gemv_ple_value_proj` | BF16 | 52.4 + 13.1 | 225 (86%), 222 (85%) | none | measured; code |

**The 4-bit `lm_head` for drafts at 2 to 8 rows (2026-12-29, spark-5, CUDA 13.0.88, SHA-781 over sparkforge `b68af51`;
measured: probes:runs/2026-12-29-SHA-781-draft-head-bench).** `gemv_lm_head_draft_m<M>`, 357.6 MB, against 1,485 µs at one row.
Every row has the one-row kernel's bits:

| M | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| µs | 1,523 | 1,436 | 1,560 | 1,579 | 1,558 | 1,626 | 1,698 |
| GB/s | 235 | 249 | 229 | 227 | 229 | 220 | 211 |

Those kernels loaded one K tile per group at 2 to 4 rows and four at 5 to 8. SHA-884 changed them to two, except at
4 rows, where one stays, after alternating launches of all three forms in one process (mean µs; measured:
probes:SHA-781-draft-head/pair-2026-12-29.txt, repeated in two more processes). At 4 rows the whole DFlash2 pass agrees:
68 ± 9 µs faster with one tile (measured: probes:runs/2026-12-29-SHA-884-pass-pairs). `verify` then gives 1,438, 1,460, 1,476,
1,527, 1,546, 1,561 and 1,599 µs at 2 to 8 rows (measured: probes:runs/2026-12-29-SHA-884-head4-pr-bench).

| M | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 4 tiles | 1,480 | 1,435 | 1,443 | 1,517 | 1,536 | 1,561 | 1,559 | 1,653 |
| 2 tiles | 1,420 | 1,440 | 1,438 | 1,524 | 1,543 | 1,552 | 1,563 | 1,559 |
| 1 tile | 1,425 | 1,503 | 1,451 | 1,475 | 1,555 | 1,557 | 1,586 | 1,572 |

**Timer changed in SHA-1341 (2026-12-25):** the times behind the two tables below read up to 12% too fast, but the
M = 1 and M = 5 kernels of a row err by similar amounts, so most percentages move by under 2 points, less than their
run-to-run spread. New times at M = 1 and M = 5: [../bench-timing.md](../bench-timing.md).

**Measured at M = 5 and M = 8 (2026-12-21, spark-5, CUDA 13.0, driver 580.178.04, sparkforge `66d0bb4`, `verify
--bench --verify-rows 2,3,4,5,6,7,8`, probes:runs/2026-12-21-SHA-979-widths-all-fix).** Weight GB/s of each variant as
a percentage of its M = 1 kernel in the same run; the targets are 95% at M = 5 and 90% at M = 8:

| kernel | format, K | M = 5 | M = 8 |
|---|---|---|---|
| `gemv_lm_head` | BF16, 2,560 | 101.8 | 103.6 |
| `gemv_ple_key_proj` | BF16, 2,560 | 92.1 | 85.6 |
| `gemv_ple_value_proj` | BF16, 2,560 | 76.3 | 69.5 |
| `gemv_gdn_in_proj` (with conv) | MXFP8, 2,560 | 93.3 | 67.5 |
| `gemv_qsa_in_proj` | MXFP8, 2,560 | 99.6 | 68.4 |
| `gemv_gdn_out_proj`, `gemv_qsa_o_proj` | MXFP8, 6,144 | 74.2, 68.8 | 55.9, 56.0 |
| `gemv_shared_gate_up`, `gemv_shared_down` | MXFP8, 2,560 and 640 | 74.9, 65.8 | 56.5, 44.5 |
| `gemv_hc_up` | BF16 | 91.9 | 81.5 |
| `gemv_hc_down_inject`, `gemv_hc_down_final` | BF16 | 53.5, 54.0 | 36.5, 37.8 |

- **The 12-bit `lm_head`** at 4 rows per warp ran at 91.0–95.1% of its M = 1 kernel at M = 2..4 (108–116 registers,
  nvcc) and 99.6–101.0% at M = 5..8 (2 rows per warp) (measured: `-widths-bf12-fix`).
- **The MoE layer on recorded routes** (layer 20 of probes:SHA-979-expert-overlap/expert-ids.tsv.gz): U = 33 at
  M = 5 and U = 53 at M = 8. The gate/up kernel took 433.5 µs at M = 5 (222 GB/s over U × 2.76 MB plus the 5.07 MB
  shared expert), 1.52× less than five M = 1 layers, and 769.4 µs at M = 8 (197 GB/s), 1.40× less than eight.
- **A verify step estimate** (the sum of isolated times of the 13 widened kernel classes, MoE at the recorded U;
  attention, the GDN recurrence and the norms left out): 52.15 ms at width 5 against 157.36 ms for five single-token
  steps of the same kernels (3.02×), and 77.64 ms at width 8 against 251.77 ms (3.24×). It is an upper bound on the
  gain, not a measured step. These figures count the shared expert twice (its `_m<M>` GEMVs on top of the MixedFused
  layer that already computes it); the corrected merged-tree figures are below.

**Measured on the merged tree (2026-12-24, spark-5, CUDA 13.0.88, driver 580.178.04, sparkforge `850c42e`, `verify
--bench --verify-rows 2,3,4,5,6,7,8`; probes:runs/2026-12-24-SHA-979-widths-merged-checkpoint and
`-widths-merged-auto`, the second with `--width-staging`).** Same measure and targets as the table above. All 135
kernel rows pass under checkpoint storage; under `auto` 121 pass and the 14 HC down width variants are planned.

| kernel | format, K | checkpoint M = 5 | M = 8 | auto M = 5 | M = 8 |
|---|---|---|---|---|---|
| `gemv_lm_head` | BF16 (12-bit under auto), 2,560 | 101.8 | 103.8 | 100.4 | 100.5 |
| `gemv_ple_key_proj` | BF16, 2,560 | 96.4 | 94.4 | 88.9 | 95.7 |
| `gemv_ple_value_proj` | BF16, 2,560 | 74.1 | 71.7 | 72.3 | 69.5 |
| `gemv_gdn_in_proj` (with conv) | MXFP8, 2,560 | 92.3 | 84.0 | 98.3 | 85.1 |
| `gemv_qsa_in_proj` | MXFP8, 2,560 | 100.3 | 81.1 | 96.6 | 80.2 |
| `gemv_gdn_out_proj`, `gemv_qsa_o_proj` | MXFP8, 6,144 | 91.6, 91.4 | 68.7, 60.8 | 91.7, 87.9 | 68.6, 68.6 |
| `gemv_shared_gate_up`, `gemv_shared_down` | MXFP8, 2,560 and 640 | 75.7, 65.9 | 53.1, 45.0 | 74.8, 61.2 | 52.5, 44.7 |
| `gemv_hc_up` | BF16 | 94.1 | 83.2 | 93.0 | 81.9 |
| `gemv_hc_down_inject`, `gemv_hc_down_final` | BF16 / 12-bit | 53.5, 54.7 | 37.4, 38.3 | planned | planned |

- **Direct x reads** (D4) lifted the K = 6,144 projections at M = 5 from 68.8–74.2% (12-21 table) to 87.9–91.7%, and
  `gdn_in_proj` / `qsa_in_proj` at M = 8 from 67.5 / 68.4% to 80.2–85.1%. Four `--width-staging` runs compare whole,
  K-chunked and direct staging per variant in design D4; at K = 2,560 and M = 8 K-chunked staging was ahead of direct
  in all four (by 2.0–5.6 points for `gdn_in_proj`, 0.0–7.8 for `qsa_in_proj`), followed up in SHA-1317.
- **Run-to-run spread is several points.** `qsa_o_proj` at M = 8 read 60.8% in one run and 68.6% in the other with
  the same kernel; single-run differences under about 8 points between variants are not evidence.
- **Until SHA-1336 split it, the HC down width kernel grew about 7.7 µs per token** (now 1.3–1.6, see the 2026-12-28 run below): `gemv_hc_down_inject` 29.9 µs at M = 1 (222 GB/s), 34.0
  at M = 2, 55.9 at M = 5 and 80.1 at M = 8 (measured, checkpoint run), still 3.0× less than eight M = 1 launches. Cause (code, with the size
  an unverified estimate): each of its 324 CTAs walks the M tokens in order (`#pragma unroll 1` in `HC_DOWN_ROWS`) and,
  for every token, re-reads that token's whole 4 × 2,560 state (20 KB) and recomputes the same combine and grouped
  RMSNorm behind two `__syncthreads`, so only the weight read is shared across tokens: about 6.6 MB of extra L2 reads
  and one barrier round per token. Computing the combine and norm once per token, outside the 324 row CTAs, is the
  obvious fix. SHA-1322 kept it out (the 12-bit width kernel changes only the weight prologue) and measured the slope
  it leaves: see the 2026-12-25 run below and the open question in [hyperconnection.md](hyperconnection.md).
- **Verify step estimates** (same method as above, with the shared expert counted once: the MixedFused layer computes
  it, so `shared_gate_up` / `shared_down` leave both sides of the sum at a mixed width). Measured at `ef7faec`
  (probes:runs/2026-12-24-SHA-979-widths-review1-checkpoint): 49.74 ms at width 5 against 149.75 ms for five
  single-token steps (3.01×), 70.95 ms at width 8 against 239.61 ms (3.38×), over 11 kernel classes. The `850c42e`
  run printed 51.29 / 75.40 ms with the shared expert in twice. Under `auto` the estimate also leaves out the
  planned HC down variants (9 classes: 43.18 ms at width 5, 63.68 ms at width 8), so it is not comparable.
- **The 12-bit HC down width kernel (2026-12-25, spark-5, CUDA 13.0.88, driver 580.178.04, SHA-1322 branch at
  `1771199`, `verify --bench --verify-rows 2,3,4,5,6,7,8`; probes:runs/2026-12-25-SHA-1322-widths-auto and
  `-widths-checkpoint`, one lane stop).** All 135 kernel rows pass under both storages: under `auto` the 14 HC down
  width variants are now generated, and every token has the 12-bit M = 1 kernel's bits. Times in µs, the 12-bit
  kernel on escape-free packed rows against the BF16 kernel on zeroed rows, same session:

  | kernel | M = 2 | M = 3 | M = 4 | M = 5 | M = 6 | M = 7 | M = 8 |
  |---|---|---|---|---|---|---|---|
  | `gemv_hc_down_inject_m<M>`, 12-bit / BF16 | 27.7 / 34.5 | 35.1 / 39.8 | 43.5 / 47.0 | 51.9 / 55.7 | 59.9 / 63.7 | 67.9 / 71.7 | 77.3 / 79.8 |
  | `gemv_hc_down_final_m<M>`, 12-bit / BF16 | 27.3 / 34.2 | 34.9 / 39.5 | 43.7 / 48.2 | 51.8 / 55.4 | 59.9 / 63.9 | 67.8 / 71.7 | 75.7 / 79.9 |

  The 12-bit width row's GB/s is reported over its packed bytes as a share of the escape-free 12-bit M = 1 kernel's
  (inject 23.7 µs, 210 GB/s in this run): 85.8% at M = 2, 45.7% at M = 5, 30.7% at M = 8. The verify-step estimates
  under `auto` now sum 11 classes, as under checkpoint: 47.72 ms at width 5 and 70.81 ms at width 8, against 49.24
  and 71.36 ms under checkpoint in the same session. This run printed 3.06× and 3.30× less than five and eight
  single-token steps, but its M = 1 side charged the 12-bit HC down kernels with planted escapes (inject 32.0 µs,
  final 27.1 µs) while the width side is escape-free (23.7, 24.6 µs). With the escape-free M = 1 times, as `verify`
  now uses (codex review cycle 3), the same rows give 2.98× and 3.21× (derived from the saved rows: 96 inject and 1
  final launch per token). The review-cycle-2 run (`2026-12-26-SHA-1322-widths-auto-review2`) gives 2.95× and 3.19×
  the same way. These derived ratios are replaced by the printed ones after the merge, in the next item.
- **The 12-bit HC down width kernel after the merge (2026-12-27, spark-5, CUDA 13.0.88, driver 580.178.04, sparkforge
  `2bb62e4`, two lane stops).** The first `--bench` runs with SHA-1341's L2-evicting warm-ups (`time_us_rotated`) and
  the timing-only `<kernel> escape-free` M = 1 rows, from which `verify` now prints the verify-step ratios itself.
  One run of `--verify-rows 2,3,4,5,6,7,8` (probes:runs/2026-12-27-SHA-1322-widths-auto-merged-retime: 178 rows pass,
  0 fail), then three of `--verify-rows 2,7` on the same binary (probes:runs/2026-12-27-SHA-1322-widths-27-repeat1 to
  `-repeat3`, all exit 0). 12-bit times in µs; M = 2 and M = 7 are the range over the four runs:

  | kernel | M = 2 | M = 3 | M = 4 | M = 5 | M = 6 | M = 7 | M = 8 |
  |---|---|---|---|---|---|---|---|
  | `gemv_hc_down_inject_m<M>` | 28.8–29.0 (one run 32.7) | 34.7 | 44.1 | 52.3 | 60.5 | 68.5–68.7 (the other two runs 77.0, 80.8) | 76.4 |
  | `gemv_hc_down_final_m<M>` | 27.9–28.4 | 34.9 | 43.9 | 52.1 | 60.2 | 68.4–69.4 | 76.4 |

  - **The widths did not move with the new warm-ups** (measured): 12 of the 14 width rows of the first run sit within
    2.1% of `widths-auto-review2`, and the repeats put M = 2 back within 0.8 µs of it.
  - **The M = 1 rows did** (measured): escape-free M = 1 reads 25.7–26.5 µs for inject and 25.3–26.1 µs for final in
    all four runs, against 24.4 µs for both before, as [../bench-timing.md](../bench-timing.md) found for short
    rotated rows that the old timer read low.
  - **`inject_m7` reads in two ranges on one binary** (measured: across the four runs above, 68.5 and 68.7 µs in two
    and 77.0 and 80.8 µs in the other two, while `final_m7`, the same kernel at N 320, read 68.4–69.4 µs in all four;
    the pre-merge `widths-auto-review2`, a different binary, read 68.5 µs). The cause is not known. The kernel code
    did not change between the four runs, but an unchanged kernel can still run slower under different conditions in
    the machine, so these runs do not tell interference in the bench from a real change in the kernel's run time.
    Read a single `inject_m7` time with both ranges in mind. One hypothesis (unverified): its timed series meets the
    20 ms slow window of [../bench-timing.md](../bench-timing.md) more often. Decision experiment: per-launch times of
    `gemv_hc_down_inject_m7` folded at 20 ms, as in probes:SHA-1353-prefill-bench-noise.
  - **Verify-step estimates under `auto`** (11 classes, first run): 48.76 ms at width 5 and 70.85 ms at width 8,
    printed as 1.65×, 2.93× and 3.22× less than two, five and eight single-token steps; the width-2 and width-7 ratios
    read 1.65–1.70× and 3.09–3.18× over the four runs. These replace the derived 2.95× / 3.19× above.
- **The HC down width kernels split in two (2026-12-28, spark-5, CUDA 13.0.88, driver 580.178.04, SHA-1336 branch over
  `ddcbba7`, `verify --bench --verify-rows 2,3,4,5,6,7,8`, no lane stop).** Main and the branch in turn, one run each per
  storage, all `gpu_shared: no`, exit 0 (probes:runs/2026-12-28-SHA-1336-bench-base-auto, `-bench-split-auto`,
  `-bench-base-checkpoint`, `-bench-split-checkpoint`). `gemv_hc_down_inject_m<M>` in µs; the split's time covers both launches,
  back to back and plain:

  | storage, kernel | M = 2 | M = 3 | M = 4 | M = 5 | M = 6 | M = 7 | M = 8 | slope, µs per token |
  |---|---|---|---|---|---|---|---|---|
  | 12-bit, one kernel (main) | 28.9 | 35.0 | 44.0 | 52.6 | 62.6 | 68.5 | 77.0 | 8.0 |
  | 12-bit, split | 27.4 | 28.6 | 29.6 | 31.5 | 33.7 | 35.2 | 36.7 | 1.6 |
  | BF16, one kernel (main) | 35.5 | 39.3 | 48.6 | 55.7 | 64.5 | 71.8 | 80.2 | 7.4 |
  | BF16, split | 32.9 | 34.0 | 34.9 | 35.7 | 36.5 | 38.7 | 40.7 | 1.3 |

  - `gemv_hc_down_final_m<M>` is within 1.6 µs of the inject row of the same run at every width except main's 12-bit
    M = 6 (60.4 against 62.6).
  - `hc_down_pre_m<M>` alone reads 4.0–4.1 µs at every width. The prototype's bench read 1.3 µs for the same work; the
    difference is not explained (unverified guess: the fixed cost of timing one short launch).
  - The verify-step estimate moves from 47.18 to 45.35 ms at width 5 and from 70.26 to 66.84 ms at width 8 (12-bit), and
    from 48.89 to 47.08 and 72.44 to 67.61 ms (BF16). It sums every widened kernel, so it also carries the other kernels'
    run-to-run change: at width 4 in BF16 it rose by 0.32 ms although both HC downs got faster. The HC down rows alone give
    2.0 ms at width 5 and 3.9 ms at width 8 (12-bit). No verify step has been measured with the split.
- **The width kernels with less work per token (2026-12-29, spark-5, CUDA 13.0.88, driver 580.178.04, SHA-1432 at `48e8646`
  against main `f029732` with its router timing fixed, `verify --bench`, no lane stop).** Every row keeps the M = 1 kernel's bits. Medians in µs: M = 8 of
  three pairs of runs, M = 3 and 5 of seven later pairs, M = 2 and 4 of eight later still, when every kernel, one-token ones included, read 1 to
  5% slower on both sides (probes:runs/2026-12-29-SHA-1432-r{1,2,5}-*, probes:runs/2026-12-30-SHA-1432-r*-* without r10, whose CPU was
  shared; tables in probes:SHA-1432-verify-width/results/spark-5-2026-12-29/, `pairs-*.txt`):

  | kernel, main → change | M = 2 | M = 3 | M = 4 | M = 5 | M = 8 | GB/s at M = 8, share of M = 1 |
  |---|---|---|---|---|---|---|
  | `gemv_gdn_out_proj` | 71.8 → 70.5 | 68.7 → 71.3 | 74.0 → 73.8 | 74.3 → 74.1 | 101.3 → 76.8 | 211, 89% |
  | `gemv_qsa_o_proj` | 71.7 → 70.7 | 68.4 → 71.5 | 74.0 → 73.8 | 74.2 → 74.2 | 104.5 → 76.6 | 212, 89% |
  | `gemv_gdn_in_proj` | 176.7 → 175.9 | 168.0 → 166.6 | 176.3 → 175.9 | 171.5 → 168.5 | 227.5 → 188.4 | 231, 89% |
  | `gemv_qsa_in_proj` | 148.8 → 148.4 | 142.6 → 142.3 | 149.7 → 147.9 | 145.3 → 142.8 | 176.9 → 149.1 | 247, 98% |
  | MoE gate/up and down, recorded routes | 222.8 → 218.6 | 291.1 → 282.5 | 373.9 → 360.1 | 424.2 → 396.0 | 739.8 → 708.8 | 214 (no M = 1 row) |

  - **Two kernels are slower alone at M = 3**, `gdn_out_proj` and `qsa_o_proj`, by 2.1 to 3.5 µs in all seven pairs. The shape stays because
    the pass is faster with it: chained, main's `gdn_out_proj` put back costs 9.6 ± 0.7 µs a layer (next item). `qsa_o_proj` is the
    same kernel at the same shape, but attention is not in that chain, so its gain in a pass is an inference. Over all 11 pairs three more are slower:
    `moe_router` at M = 2 (+0.4 µs in 10, but no change in the chain, 0.6 ± 1.1 µs a layer saved), and `gemv_shared_down` at M = 2 (+0.7 in 11)
    and `gemv_shared_gate_up` at M = 4 (+0.3 in 10), which the fused MoE layer does not launch.
  - **Three pairs are not enough.** `gemv_qsa_in_proj` read 2.0 and 3.8 µs slower at M = 2 and 4 in the first three, and 0.2 and 1.7 faster in the eight
    after. At M = 5 `qsa_o_proj` read 12.7 and 7.5 µs slower in two of the first three pairs, and tied in the seven
    after. Main's kernels show the same slow state (87.8 against 74 µs once).
- **The same kernels chained as a pass overlaps them** (48 layers in one captured graph, attention left out, 40 paired repeats a width, spark-5,
  2026-12-29; measured: probes:SHA-1432-verify-width/results/spark-5-2026-12-29/steps/):

  | M | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---|---|---|---|---|---|---|
  | main, ms | 31.20 | 36.62 | 41.94 | 48.53 | 54.11 | 60.86 | 65.92 |
  | change, ms | 29.54 | 33.59 | 37.92 | 42.47 | 46.01 | 51.00 | 54.01 |
  | saved, paired mean, ms | 1.62 | 3.08 | 4.04 | 6.01 | 8.11 | 9.96 | 11.96 |

  At M = 5 the recurrence saves 2.87 ms of the 6.01, `gdn_out_proj` 1.06, gate/up 0.83, `gdn_in_proj` 0.39, down 0.28, the up mixer 0.13
  and the router 0.10. No kernel slows the pass beyond 1.4 standard errors at any width. Main's one-token recurrence copies no state here, so the engine's
  extra copy of a state per layer is not counted.
- **Judge a shape in the chain, not alone** (measured, the two items above and probes:SHA-884-pass-pairs). A block of 64 output rows won alone at
  M = 2 to 8 on a prototype, yet slowed the chained pass at M = 2, so M = 2 keeps 8 rows.
- **The width MoE layer against an f64 reference** (added in review): every row of every routing, the new
  `identical` routing included, sits within 3.7e-3 at widths 2–8 (tolerance 1/64).

**Stale rows (checked 2026-12-18).** Two commits since the numbers above changed the MoE kernels, so the
`moe_mixed_gate_up` / `moe_mixed_down` and `moe_router` rows describe older code: SHA-995 (PR #126) made
`moe_mixed_down` prefetch its routed tiles and the shared expert's down rows before its PDL wait, and SHA-942 (PR #147)
rebuilt `moe_router`'s top-k without serial rounds (code: `git log 7514697..origin/main -- src/codegen.rs src/plan.rs
src/engine/`). The measured step is now 32,988 µs at 4K after SHA-995 and about 33.45 ms at SHA-942's base (measured:
`runs/progression.md` rows for #126 and #147). The other rows' kernels have no commit since `7514697`.

Before sparkforge had its own speculative runtime, the only GB10 whole-step verify reference came from vLLM's MTP k = 4
runs on a repeated-passage prompt (63.5–65.1 ms per engine step at 4K–128K against 35.3–36.5 ms with MTP off;
measured: probes:SHA-774-flash-next-runtime/README.md §2 and §3). Speculative speeds on the repeated-passage prompts are
no longer cited for either engine (answers end after 30–45 tokens and loop; probes:SHA-914-final-bench/results-28d236a.md);
use the real-task and 8 A/B prompt measurements at the top of this section and under "Which k on GB10?" below.

## What the measurements say

1. **sparkforge's own M > 1 numbers are in the tables above** (measured, 2026-12-21 through 2026-12-29). In the initial
   SHA-979 build (2026-12-21) the large BF16 and MXFP8 projections held at M = 5 while the K = 6,144 MXFP8 projections,
   the small-N shared expert, `ple_value_proj` and the HyperConnection down GEMV fell off; since SHA-1336 (split HC down:
   per-token slope 7.4–8.0 → 1.3–1.6 µs/token) and SHA-1432 (f32 accumulation and 64-row tiled K = 6,144 blocks),
   `gdn_out_proj` / `qsa_o_proj` and `gdn_in_proj` hold 89% of M = 1 and `qsa_in_proj` 98% even at M = 8 (measured,
   tables above). Start from the M = 1 lessons in [gemv-m1.md](gemv-m1.md#what-the-measurements-say): the GEMVs are
   latency-bound alone (`long_scoreboard` first, issue on 10–18% of cycles), wave tails cost the N = 2,560 projections
   about 8 points, and registers above 64 cost a CTA per SM.
2. **U at M = 5 is about a third below uniform routing** (33.3 against 48.1), and per-layer U ranges from 25–27 to
   45–46 (measured: [../moe-routing-flash-next.md](../moe-routing-flash-next.md)). A grouped verify kernel's work per
   layer therefore varies by almost 2× across layers and from step to step.
3. **Real routes, not uniform draws, belong in the bench.** A uniform-route bench overstates U at M = 5 by about 44%
   (unverified arithmetic in the routing page). The dumped routes are in
   probes:SHA-979-expert-overlap/expert-ids.tsv.gz.
4. **The gb10-kernel-lab live traffic accepted 82% of drafts** (92%, 86%, 79%, 72% by draft position), about 4.3
   tokens per verify step, while the A/B benchmark prompt accepted 47–58% (measured in vLLM: lab:REPORT.md §5). The
   verify GEMVs run every step whatever the acceptance, so their cost per emitted token falls as acceptance rises.
5. **FlashInfer 0.7.7's fastest GB10 backends barely slow down from M = 1 to M = 8 on the large projections, and
   less than 25% to M = 32 on every shape** (measured, external: probes:SHA-1261-flashinfer-3170/results/summary-cold.md,
   best backend per cell, cold L2 with the read flush). NVFP4 `qkvz` (16,384 × 2,560) 101.7 / 102.5 / 104.4 µs at
   M = 1 / 8 / 32, `out` (2,560 × 6,144) 39.6 / 39.6 / 41.3; MXFP8 `qkvz` 188.3 / 190.2 / 190.6, `out` 72.4 / 72.4 /
   73.9. The small shapes move more: NVFP4 `gu` (1,280 × 2,560) 9.2 / 9.3 / 11.3 µs (+24% at M = 32, where the fastest
   backend changes from cute-dsl to b12x), `down` (2,560 × 640) 5.2 / 5.1 / 6.2 (+18%), MXFP8 `gu` 16.0 / 17.5 / 17.1
   (+9.6% already at M = 8). The full M = 1 and 8 table, with sparkforge's own numbers beside it and the caveats, is
   in [gemv-m1.md](gemv-m1.md#external-bars-flashinfer-077-on-this-gb10). Limits: these kernels take FP4 and FP8
   activations, not BF16, so the row does not say whether a BF16 CUDA-core GEMV or an `mma.sync` one holds up to M = 5
   (the open question below), and the harness has no M = 2..5 point.

## Design constraints already decided

- **One K-split per linear, chosen for M = k + 1 and reused at M = 1** (decision 8 of
  `openspec/changes/add-inference-engine/design.md`, "Shape-invariant target math" and "One K-split per linear";
  D8 in the design amendment, PR #11; SHA-756 and SHA-775 comments, 2026-11-20). Every kernel that runs in both decode
  and verify must compute each row with the same reduction partition and order, so a position's logits are bitwise
  identical in both shapes and greedy output does not change with MTP on or off (code: design). The basetenlabs
  reference lets its split grow with M and so promises only distributional equivalence; sparkforge rejected that
  (SHA-775 comment).
- **What that means for today's kernels** (code: `src/plan.rs`): the BF16 and MXFP8 GEMVs do not split K across CTAs
  (each warp owns whole rows), so only their in-warp lane slicing and shuffle order must stay fixed. The dense NVFP4
  GEMV splits K to reach about 20 busy warps per SM, with the split computed from tiles × slots (`plan_gemv_fp4`); the
  F9 MoE kernels compute theirs from the top-k count (`knee_splits`, `plan_moe_mixed`); the HyperConnection down GEMV
  splits across its 4 streams (`plan_gemv_hc`). Inference (unverified): a verify kernel that derived the MoE split
  from U instead of the top-k count would change the per-row partition, so the split has to be fixed per linear at
  plan time, and a graph captured once must cover U from 10 to 50 with a fixed grid (idle CTAs exiting, or persistent
  CTAs dealing work).
- **CUDA cores or `mma.sync` is one choice for both shapes.** Inference (unverified): `mma.sync` does not promise the
  same summation order as a chain of FMAs, so a verify GEMV on tensor cores would force the M = 1 GEMV onto the same
  tensor-core path to keep bits identical, and that M = 1 path would then have to match today's 89–96% isolated
  (87–91% in the graph) for the large projections. One tensor-core kernel does match it in isolation for MXFP8
  (SHA-1313, "Tried" below). TensorFold's expert kernel takes this route: one `mma.sync` kernel
  for 1 to 16 rows (published, below).
- **Derive tiles, rings and grids from GB10**, not from the datacenter reference: 101,376 B of shared memory per
  block, 48 SMs (a two-wave grid is about 96 CTAs, not about 300), 24 MiB of L2 (SHA-979, SHA-756 comment; design.md
  "Transfer rules").
- **Shared memory for staged activations grows with M.** The BF16 and MXFP8 GEMVs stage the activation row in shared
  memory, K × 2 bytes per CTA (code: `smem_bytes: l.k * 2` in `plan_gemv` and `plan_gemv_mx8`); the NVFP4 GEMV stages
  nothing (`smem_bytes: 0`). Staged naively at M = 5, K = 2,560 needs 25,600 B (3 CTAs per SM with the 1 KB per-block
  reservation), and K = 6,144 (`gemv_gdn_out_proj`, `gemv_qsa_o_proj`) needs 61,440 B, so only one CTA fits per SM
  (unverified arithmetic from the code and [../gb10.md](../gb10.md)). The HyperConnection down GEMV keeps one stream
  in static shared memory (2 × hidden bytes plus scratch, under the 48 KB static limit, code: `plan_gemv_hc`): at
  M = 5 that is about 25.6 KB, still under the limit (unverified arithmetic).
- **Registers grow with M.** A warp with r output rows holds r × M accumulators per lane (unverified: depends on the
  kernel). The BF16 GEMV uses up to 4 rows per warp (code: `plan_gemv`), so 20 accumulators at M = 5. Each step past
  64 registers per thread costs a resident CTA per SM ([../gb10.md](../gb10.md#occupancy-by-register-count), measured).

## Tried, and what happened

**Decision experiment D1 (SHA-979, 2026-12-20, spark-5, CUDA 13.0, driver 580.178.04, sparkforge `02b263d`, the
:8112 lane idle before and after).** sparkforge's CUDA-core width variants (`gemv_<linear>_m<M>`: the M = 1 kernel's
per-row chain with M accumulators, each weight chunk loaded once for all rows, M rows staged in shared memory) against
throwaway swap-AB `mma.sync` versions, in one harness with `verify`'s timing method (measured:
probes:SHA-979-gemv-mma/results/run1, harness and README in probes:SHA-979-gemv-mma). Weight GB/s as a percentage of
the M = 1 kernel in the same run:

| M | `lm_head` (BF16) CUDA-core | `lm_head` `mma.sync` | `gdn_in_proj` (MXFP8) CUDA-core | x read via L1 | `mma.sync` |
|---|---|---|---|---|---|
| 1 | 100.0 (243 GB/s) | 87.1 | 100.0 (265 GB/s) | 98.7 | 52.9 |
| 4 | 102.9 | 88.0 | 98.4 | 93.2 | 56.4 |
| 5 | 106.2 | 89.2 | 98.9 | 93.4 | 53.8 |
| 6 | 106.0 | 89.2 | 93.1 | 89.0 | 55.1 |
| 7 | 107.9 | 91.6 | 78.8 | 84.5 | 52.4 |
| 8 | 107.2 | 91.3 | 66.9 | 79.1 | 55.3 |

- **BF16 holds on CUDA cores to M = 8** (measured). The `mma.sync` prototype stays 9–13% below M = 1 at every width.
- **MXFP8 holds to M = 5, falls at M = 7–8** (measured), and the untuned `mma.sync` prototype is slower still
  (about 53–57% at every M, including M = 1), so D1's rule keeps CUDA cores for both classes. The prototype reads 8 B
  per weight row per lane per block; it bounds nothing about a tuned tensor-core MXFP8 GEMV.
- **Where the MXFP8 rate goes at M = 7–8** (inference from `ptxas -v` and the 101,376 B per-block limit): 35,840 and
  40,960 B of staged activations and 78–80 registers leave 2 CTAs (16 warps) per SM, below the ~20-warp knee
  (`FP4_WARPS_PER_SM`). Reading x through L1 instead of staging it recovers M = 8 from 66.9% to 79.1% (measured, same
  run), so occupancy is part of the loss, not all of it; the rest is unexplained (the per-row work is about 210
  instructions per 16-byte chunk at M = 8, unverified arithmetic).
- **Across every Flash Next BF16 and MXFP8 GEMV** (measured, `verify --bench --verify-rows 2,3,4,5,6,7,8`,
  probes:runs/2026-12-20-SHA-979-widths-d1): every row of every width is bitwise the M = 1 kernel's row. At M = 5,
  `lm_head` 104.5%, `gdn_in_proj` 97.5%, `qsa_in_proj` 97.2%, `ple_key_proj` 95.1%, `ple_value_proj` 84.2%,
  `gdn_out_proj` and `qsa_o_proj` (K = 6,144, one CTA per SM from M = 5) 72.3–72.5%, `shared_gate_up` 74.7%,
  `shared_down` 62.8%. At M = 8 the MXFP8 GEMVs are at 42–69%.

**MXFP8 weights on the BF16 tensor cores (SHA-1313, 2026-12-27, spark-5, CUDA 13.0.88, driver 580.178.04, against the
emitted kernels of sparkforge `04ed560`).** One swap-AB `mma.sync m16n8k16` kernel for every width: activations stay
BF16, and each E4M3 byte is expanded to BF16 with its block scale folded in. The design is b12x's
`MXFP8MultiRowTCGemvKernel` (FlashInfer fork local-inference-lab/flashinfer, Apache-2.0, read at `5a63b90`), rewritten
for row-major scales with partial sums added in a fixed order. µs per launch, CUDA-core → tensor-core, medians of
three runs with the GPU to themselves (measured: probes:SHA-1313-mxfp8-tc-gemv/README.md, `out2/`; synthetic weights):

| linear | M = 1 | M = 5 | M = 8 |
|---|---|---|---|
| `gdn_out_proj` (`qsa_o_proj` has the same shape) | 67.4 → 67.1 | 73.1 → 67.5 | 101.2 → 67.6 |
| `gdn_in_proj` (not equal work: only the CUDA-core side runs the conv1d) | 175.2 → 173.6 | 177.0 → 180.9 | 218.8 → 175.4 |
| `qsa_in_proj` | 149.2 → 148.3 | 150.9 → 148.5 | 170.1 → 151.7 |
| `shared_gate_up` | 16.4 → 16.2 | 20.7 → 16.0 | 29.9 → 16.1 |
| `shared_down` | 9.3 → 9.1 | 13.1 → 9.1 | 18.5 → 9.1 |

- **Every row at M = 1, 2, 5 and 8 has that row's M = 1 bits**, all 254 non-NaN E4M3 bytes decode exactly at 115 block
  scales (2^-107 to 2^7), and the error against f64 is no larger than the CUDA-core kernel's (measured).
- **Not built: at MTP's M = 5 it saves too little.** 0.16 ms per verify step over the four projections, or 0.27 ms for
  the K = 6,144 pair alone, against 3.4 ms at M = 8 (unverified arithmetic: isolated times × 36, 48 and 12 launches).
  The 0.16 and 3.4 ms include `gdn_in_proj`, whose tensor-core side leaves out the conv1d, so they are too high by that
  unmeasured cost.
  The decode step launches neither shared-expert GEMV (the fused MoE kernels compute them), so their gains do not
  count. Adopting it would change the M = 1 bits and the spec's f32 sum over K. **The 3.4 ms is out of date:** SHA-1432
  has since made the CUDA-core kernels faster at M = 8. The next item has today's numbers.
- **Re-timed 2026-12-31 against sparkforge `d6eb91f`: still not built, because the gain in the pass is at M = 8, not at M = 6**, which
  DFlash2's default of 5 drafts verifies (measured, spark-5, CUDA 13.0.88, driver 580.178.04, synthetic weights, GPU and CPU not shared;
  probes:SHA-1313-mxfp8-tc-gemv/README.md, stages 2 and 3). Alone, medians of three runs in µs, and in a captured pass of 48 layers without
  attention, ms saved, paired mean ± one standard error of 40 repeats:

  | linear | alone, M = 1 | M = 6 | M = 8 | pass, M = 5 | M = 6 | M = 8 |
  |---|---|---|---|---|---|---|
  | `gdn_out_proj` | 64.6 → 64.3 | 70.7 → 64.5 | 72.5 → 64.5 | 0.11 ± 0.07 | 0.15 ± 0.08 | 1.10 ± 0.09 |
  | `gdn_in_proj` (alone without, in the pass with its conv1d) | 163.9 → 160.8 | 172.1 → 166.8 | 169.3 → 162.2 | 0.02 ± 0.09 | -0.06 ± 0.09 | 0.38 ± 0.09 |
  | `qsa_in_proj` | 139.0 → 143.0 | 145.2 → 137.6 | 143.2 → 142.2 | not timed | not timed | not timed |

  The rule, written before the run, asked for more than two standard errors at M = 6. Identical kernels put back in the same run read up to
  0.26 ± 0.12 ms, so 0.15 ms may be chance. A 9% gain alone was 0.15 ms in the pass, where 48 launches × 6.2 µs would be 0.30. Why the gain appears
  between 6 and 8 rows is not known. The two M = 8 gains were not timed together, nor was the one-token pass.
- **Whether to prefetch depends on the linear** (same run): prefetching a block's weights before the wait made `gdn_out_proj` 0.36 to 0.68 ms a pass
  faster, and `gdn_in_proj` 0.57 to 1.79 ms slower, on tensor cores with 16 and 20 warps a block.
- **Promoted to `Soon` (2027-01-02):** `--drafts auto` (SHA-1545, PR #265) is now merged and default, actively verifying
  M = 8 rows on high-confidence code and arithmetic rounds (where stage 3 measured +1.10 ± 0.09 ms on `gdn_out_proj` and
  +0.38 ± 0.09 ms on `gdn_in_proj` over 48 layers). `SHA-1313` is promoted to `Soon`, and `SHA-1636` tracks auditing the
  M = 7/8 round share from recorded `--drafts auto` runs. Before building, audit that share (`SHA-1636`), then time M = 1
  and M = 7 (and both projections together) in the chained pass.
- **Shape that won: many warps, short streams, no split-K** (measured). 20 warps × 128 columns, every load in flight at
  once, for `gdn_in_proj` and `qsa_in_proj`; 10 × 256 for `shared_gate_up` and 16 × 384 for K = 6,144, each with two
  128-column steps in flight. At K = 2,560, 4 or 5 warps were 4–6% slower at M = 1.
- **Not measured:** real weights, scales above 2^7 (the BF16 factor overflows there), and the one-token pass with PDL.
  `gdn_in_proj`'s conv1d on tensor cores was timed only in the 2026-12-31 pass.
- **CUDA 13.0.88's `ptxas` rejects `cvt.rn.bf16x2.e4m3x2`** for `sm_121a`, so the probe places the bits and folds the
  exponent bias into the scale multiply (measured: compile).

The nearest earlier probes were functional: on spark-5 a 1-D bulk async copy (`cp.async.bulk` with
`mbarrier` completion) of 4 KB matched byte for byte, and `cvt.rn.f16x2.e2m1x2` decoded all 256 FP4 byte values,
so a loader-warp `mma.sync` GEMV is buildable on GB10; its speed was not measured (measured, functional only:
`openspec/changes/add-inference-engine/design.md`, SHA-756 comment of 2026-11-20).

## Published, not yet tried on GB10

Looked up 2026-12-02 and 2026-12-10 (FlashInfer v0.7.7, SHA-1194); each PR's title, date and quoted numbers were read
from the PR itself that day, and TensorFold's kernels from its source at `202e7e26a` with their commit messages.
A fourth lookup on 2026-12-18 (window 2026-12-10 to 2026-12-18; four standard searches over vLLM, FlashInfer, llama.cpp,
SGLang, TensorFold, DGPP and the NVIDIA GB10 forum, results not read past their summaries) found no new pull request
or kernel for few-row GEMVs on sm_120/sm_121. The nearest hits were not kernels to try: an open DS4 fork PR from
2026-05-24 that runs a two-token MTP verify as one batched forward (TrevorS/ds4 #14, about +2 tok/s), a DSpark
write-up whose verifier reads K+1 rows per step (forum, no kernel), and a forum plan for a DP4A small-M GEMV (no
result). A fifth lookup on 2026-12-27 (window 2026-12-18 to 2026-12-27, MXFP8 few-row GEMVs) found b12x's
`MXFP8MultiRowTCGemvKernel` (local-inference-lab/flashinfer PR #547, merged 2026-12-18; 1,792 × 5,120 at 38.55 µs for
M = 1 and 38.21 µs for M = 8 on GB10 by its authors) and its SM121 split-K and warp tuning (PRs #614 and #596). Its
design was then tried here ("Tried", SHA-1313). Numbers are the authors', not re-run here. "On GB10 by its authors" means the authors report a DGX Spark measurement;
it is still "not yet tried on GB10" in sparkforge until a probe here reproduces it.

| technique | source, license, date | reported result | what it would test here |
|---|---|---|---|
| CuTe DSL BF16 skinny GEMM for M = 1, 2 and 4 with per-shape plans chosen by measurement, routed only on capability `(12, 1)` (`SM121_SKINNY_GEMM_PLANS`) | vLLM PR #62956, Apache-2.0, merged 2026-10-31 | On GB10 by its authors, CUDA graph, weights rotated out of L2: 238–283 GB/s at M = 1; 1.04–1.36× faster than cuBLAS at M = 2 and 4. Per shape the time hardly moves with M: (12,576 × 4,096) 429 / 425 / 429 µs and `lm_head` (77,440 × 4,096) 2,663 / 2,655 / 2,581 µs at M = 1 / 2 / 4. With MTP k = 3 (one M = 4 verify plus three M = 1 drafts) the decode step fell 3.6% | The nearest published GB10 evidence that a BF16 GEMV stays bandwidth-bound to M = 4: about 240 GB/s at all three M for the 12,576 × 4,096 shape (unverified arithmetic: 103 MB of BF16 weights over 425–429 µs). The PR does not say whether the kernel uses tensor cores (not checked here) |
| Few-row GEMM for 2–24 activation columns: each weight read once and decoded into int8 MMA fragments, a per-warp `cp.async` ring, weights prefetched to L2 first on Spark | llama.cpp PRs #31533 (merged 2026-11-12) and #32610 (NVFP4, merged 2026-12-02), MIT | On GB10 by its authors: the tensor-core few-row path only beats the vector kernel from 9 tokens for NVFP4 (from 8 with 4-bit activations); on DGX Spark the few-row verify pass is 1.06–1.16× faster at 12–24 tokens (1.13× is their RTX 5090 figure) | The nearest published GB10 evidence on CUDA cores against tensor cores: in their kernel, tensor cores did not pay below about 8 rows, which covers all of M = 2..5 |
| Few-row grouped MoE GEMM (MUL_MAT_ID) for 2–8 tokens, an expert/entry table built in shared memory | llama.cpp PR #32065, MIT, merged 2026-11-17 | On GB10 by its authors: pays from 2 tokens; Qwen3.6-35B-A3B 1.03–1.10× at 2–8 tokens | The grouped verify kernel: each distinct expert read once for every token row that picked it |
| One NVFP4 expert kernel for 1 to 16 rows: `mma.sync m16n8k16` with the token rows as the A operand and FP4 pairs converted to BF16 as the B operand, the E4M3 block scale applied to each MMA output, an expert-major plan built on the GPU, no split-K | TensorFold `202e7e26a` (github.com/ashhart/TensorFold, Apache-2.0), `zig/kernels/cuda/nvfp4_experts.cu` | No isolated number published. At M = 5 it uses 5 of 16 MMA rows | One code path for M = 1 and M = 5, which meets the shape-invariance rule by construction. Whether it holds the bandwidth at M = 1 is the question (unverified on GB10) |
| Equal-wave dealing of expert work units, two warps per unit when every half unit fits the grid | TensorFold `202e7e26a`, `nvfp4_expert_waves` in `nvfp4_experts.cu`, commit `0afe9dd51`, 2026-10-28 | On GB10 by its authors, routed gate/up: −6% time at one row, −11% at four, −2% at five and eight | Wave tails at verify, where the work per layer moves with U |
| Gathered-row W4A16 GEMV for a sparse draft `lm_head`: a half-warp per picked row, tokens the fastest grid axis so shared rows hit L2 | FlashInfer PR #9780, Apache-2.0, merged 2026-11-20 | On GB10 by its authors: 217 GB/s at M = 1. Bench method as in [gemv-m1.md](gemv-m1.md)'s row for this PR: the run behind 217 GB/s is not stated (rotated inputs, or the benchmark script's per-iteration L2 flush at 209 GB/s), so no write-flush flag, no confirmation either | The drafts' `lm_head`: drafts originally used the main 1.27 GB `lm_head` (SHA-775), so four drafts read about 5.1 GB per step at M = 1 (unverified arithmetic); SHA-781 / SHA-1484 built the 357.6 MB dense 4-bit draft head (now default for both `--mtp` and `--drafter`), while a gathered-row sparse draft head remains untried |
| A loader warp streams pre-packed weights into a shared-memory ring with `cp.async.bulk` and an `mbarrier`; the other warps run `mma.sync` with the weights as the 16-row operand, for 1–16 token rows | basetenlabs/deepseek-ultrafast `76766a9`, Elastic License 2.0 (ideas only, copy no code), studied 2026-11-20 (SHA-756 comment) | Datacenter Blackwell; tuned for about 228 KB of shared memory per SM and about 300 CTAs; its K-split grows with M | The bulk copy and the FP4 conversion work on GB10 (see "Tried"). Ring depth and grid must be re-derived, and the K-split fixed per linear |
| Opt-in split-K for the dense Trellis W4A16 GEMM, scoped to SM120/SM121: a stripe schedule with lock-ordered cross-CTA finalize; the plan picks the slice count by heuristics — at most 8 slices, an even split, at least 512 of K per slice for every two live 16-row blocks, every slice co-resident within one SM wave | FlashInfer PR #9731, Apache-2.0, merged 2026-11-24 | RTX PRO 6000 (188 SMs), cold L2: 6144×1024 at M = 1..16, 111.5–116.4 → 32.2–33.2 µs (3.37–3.62× at 8 slices); 4096×6144 at M = 1, 73.8 → 28.5 µs (2.59× at 4 slices). Split-K differs from whole-tile by ≤ 1.1e-4 relative; at a fixed slice count a row's bits are equal across M and positions and neighbours do not matter; every split row was bit-identical across runs and under CUDA-graph replay; the default slice count is within 9% of the fastest swept case (geomean 1.008 over 24) | A published answer to how many splits at M = 2..5 on a small grid: the heuristics are a cross-check for SHA-979's split counts and the 20-warp knee before that ticket is sized, and the bit-stability property is what a graph-replayed verify needs. Trellis/EXL3 is not Flash Next's format, so this is a design reference, not a kernel to port; every count must be re-derived for 48 SMs |
| Marlin W4A16 at the shape of a draft `lm_head`, NVFP4 weights quantized at load | SGLang PR #56441, Apache-2.0, open since 2026-12-08 | On GB10 by its authors, CUDA graph, 248,320 × 2,048: 1.275 / 1.298 / 1.301 / 1.316 ms at M = 1 / 7 / 8 / 14 | The bar for `gemv_lm_head_draft_m<M>`; more in [gemv-m1.md](gemv-m1.md) (looked up 2026-12-29, SHA-781) |

## Open questions

- **At what M does a verify GEMV stop being bandwidth-bound on GB10? Answered through M = 8 for Flash Next's CUDA-core
  verify projections (SHA-979, SHA-1336, SHA-1432).** D1 (2026-12-20, "Tried") showed BF16 `lm_head` holds to M = 8 and
  MXFP8 `gdn_in_proj` held to M = 5–6; SHA-1336 cut HC down's per-token slope from 7.4–8.0 to 1.3–1.6 µs/token, and
  SHA-1432's f32 accumulation and 64-row tiled K = 6,144 blocks brought `gdn_out_proj` / `qsa_o_proj` (89%),
  `gdn_in_proj` (89%) and `qsa_in_proj` (98% of M = 1) close to bandwidth-bound even at M = 8 (measured, above). What
  remains open: why tensor-core MXFP8's chained-pass gain (`gdn_out_proj` 1.10 ± 0.09 ms, `gdn_in_proj` 0.38 ± 0.09 ms,
  SHA-1313) appears between M = 6 and M = 8, and whether `--drafts auto`'s M = 7/8 share justifies building it
  (`SHA-1636`, below). The earlier state of this question (preserved): the issue estimate above says not before M = 5
  on CUDA cores (unverified); vLLM's skinny GEMM takes the same time at M = 1, 2 and 4 on GB10 (published, PR #62956);
  and llama.cpp's GB10 data put the tensor-core crossover at 8–9 rows (published, PR #32610). FlashInfer's own GB10 numbers
  (item 5 above, measured) are flat to M = 8 on the large projections but use FP4 and FP8 activations and have no
  M = 2..5 point, so they do not settle the BF16 question.
- **Can the verify kernel also be the M = 1 kernel without losing bandwidth?** Shape invariance means one path for
  both. For BF16 and NVFP4 (and today's CUDA-core MXFP8), the width kernels keep M = 1's bits by construction without
  changing M = 1 (measured). **Answered for tensor-core MXFP8 in isolation, 2026-12-27: yes for the linears whose two
  kernels do equal work**, `gdn_out_proj`, `qsa_in_proj` and the two shared-expert ones (SHA-1313, "Tried"), and in
  stage 3 (2026-12-31) `gdn_in_proj` with its conv1d was timed in the chained pass at M = 5, 6 and 8 (+0.02, −0.06,
  +0.38 ms). Still open for `SHA-1313` (promoted to `Soon`, gated on `SHA-1636`): M = 1 and M = 7 in the chained pass,
  `qsa_in_proj` in the pass, scales above 2^7, and real weights.
- **Loader-warp `mma.sync` or CUDA-core dequant for the NVFP4 expert shapes?** CUDA-core grouped MoE with SHA-1432
  reaches 396.0 µs at M = 5 (240 GB/s) and 708.8 µs at M = 8 (214 GB/s) on recorded routes (measured, above), and
  SHA-804 measured M = 1 loads alone at 147–151 µs against 162–167 µs for the layer ([moe-grouped-gemv.md](moe-grouped-gemv.md)).
  Loader-warp `mma.sync` remains untried; decision experiment (SHA-756 comment): benchmark the 2,560 × 640 and
  640 × 2,560 expert GEMVs both ways with `verify --bench`, L2 rotated, at M = 1 and M = 5..8.
- **How should a captured graph deal U distinct experts? Answered: a fixed grid sized for U_max, idle groups exiting.**
  The idle cost, the gap between the layer's GB/s at the recorded U and at U_max on the same grid, was −0.5% to +0.9%
  at M = 5 and +0.5% to +1.0% at M = 8 in three spark-5 runs, with one +14.6% outlier at M = 8 in a run where the
  storage option cannot touch the MoE (measured: probes:runs/2026-12-21-SHA-979-widths-all-fix, `-widths-bf12-fix`,
  `-widths-all`; design.md of `add-small-batch-decode-gemv`). Under the 5% threshold, so persistent CTAs were not
  built. Falsifying test: a plan with `u_max = 53` timed against the U_max = 80 grid at M = 8 on the same routes.
- **Stage activations in shared memory or read them from L2? Answered (D4, 2026-12-22, four runs to 2026-12-24):**
  an MXFP8 variant reads x through L1/L2 where staging fits fewer than 3 CTAs per SM; BF16 keeps whole staging. See
  "Measured on the merged tree" above. K-chunked staging at K = 2,560 and M = 8 (SHA-1317) no longer leads once the sums run in f32: without
  its convolution `gdn_in_proj` takes 177.7 µs with x staged whole, 181.8 read directly and 181.5 in tiles of 1,024, each ± about 3
  (measured: probes:SHA-1432-verify-width/results/spark-5-2026-12-29/steps/proj-m8.txt).
- **Does a verify step cost close to its byte floor? Answered (2026-12-29 to 2027-01-02).** Its floor at U = 33 is
  about 39.6 ms at 262.6 GB/s against 27.9 ms for a plain step (unverified arithmetic). Measured: in the chained 48-layer
  pass without attention (SHA-1432, probes:SHA-1432-verify-width/results/spark-5-2026-12-29/steps/), M = 5 takes 42.47 ms
  (and 41.42 ms at `d6eb91f` in SHA-1313 stage 3; 53.50–54.01 ms at M = 8). In a full-model MTP round at M = 5, the
  verify pass dropped from 50.0 to 45.9 ms with SHA-1432, then shed ~3.1 ms/round from single-launch `gdn_recurrence_m5`
  (SHA-1493, round 61.0 → 57.9 ms) and ~1.6 ms/round at 4K from single-launch `qsa_sparse_attention_rows` (SHA-1315,
  PR #247: 178.1 → 43.1 µs/layer). With DFlash2 `--drafts auto` (SHA-914 at `28d236a`), total round time (including the
  ~5.8–6.3 ms draft pass) runs 51.2 to 64.9 ms across the 6 real tasks (measured). Still open: a fresh node-level
  overlap-window ranking of the post-SHA-1493 / post-SHA-1315 verify pass at M = 5 and M = 8.
- **Which k on GB10? Answered (SHA-775 through SHA-1545, 2026-12-27 to 2027-01-02).** For MTP, k = 3 is best on average
  (55.84 vs 55.26 tok/s at k = 4, SHA-1493). For DFlash2, fixed k = 5 was best (63.78 tok/s on 8 A/B prompts, SHA-884),
  and `--drafts auto` (SHA-1545, PR #265, default) now picks 2, 4, 6 or 7 drafts per round (M = 3, 5, 7, 8) from drafter
  confidence, reaching **70.02 tok/s** on the 8 A/B prompts and **68.94 tok/s** on the 6 real 4K/16K tasks at `28d236a`
  (SHA-914). Historical progression preserved below. A speculative round costs k drafts plus one verify at width k + 1,
  and emits the acceptance length AL(k) tokens. The terms, each with how it is known:
  - **Verify widened GEMV classes**, isolated sums under `auto`: 34.57 / 38.55 / 44.50 / 48.76 ms at width 2 / 3 / 4 / 5
    (measured: probes:runs/2026-12-27-SHA-1322-widths-auto-merged-retime). The same run puts one token's sum at 28.55 ms.
  - **The rest of a row** (attention, indexer, GDN recurrence, norms) has no width kernel; looping the M = 1 kernels
    costs about 2.0 ms per row: `gdn_recurrence` 31.6 µs × 36, `qsa_sparse_attention` 32.9 µs × 12, indexer prep and
    select about 0.2 ms at short context; norms, RoPE and residual adds are untimed (measured rows from the same run; the
    sum is unverified). Check: 28.55 + 2.0 ms is within 1 ms of the measured 31.47–31.78 ms plain 4K step (PR #157).
  - **A draft** is about 4.9 ms: the 12-bit `lm_head` at M = 1, 3.8–4.2 ms (measured, PR #157 and the run above), plus
    the MTP layer, about 0.7 ms as the sum of one QSA layer's and one MoE layer's rows, 3 HC mixers and the two
    2,560 × 2,560 input projections (unverified sum), plus `argmax_advance`.
  - **AL(k)** = 1.78 / 2.35 / 2.74 / 3.03 for k = 1..4, from vLLM's per-position acceptance on the fleet suite
    ([sampler.md](sampler.md#how-mtp-changes-the-sampler); unverified for sparkforge's own drafts).

  Model (unverified inference from those terms): tok/s ≈ AL(k) / (4.9 k + G(k + 1) + 2.0 (k + 1)) gives 40.9 / 43.1 /
  40.8 / 38.7 tok/s at k = 1 / 2 / 3 / 4 (rounds of 43.5 / 54.3 / 67.2 / 78.4 ms), against 31.6 for plain decode and vLLM's measured 51.60 at k = 4. On these
  numbers k = 2 wins, and k = 4, the ticket's choice, is the slowest of the four. The draft `lm_head` is 15–20% of a
  round; cut to about 0.5 ms (a truncated draft head, SHA-781) the model gives 48–50 tok/s at k = 2–3. What would change
  it: an in-graph verify that overlaps better or worse than the isolated sum, a cheaper per-row rest once attention or
  the recurrence is widened, and sparkforge's real AL(k). Decision experiment (SHA-775, stops the `:8112` lane): a
  node-level trace of the greedy verify step at widths 3 and 5 and of one draft, then recompute the model; then measure
  AL(k) and tok/s at k = 1..4 on the fleet A/B prompts and pick k by tok/s.

  **Measured at k = 4 (SHA-775, 2026-12-29; only k = 4 was run).** On the 8 A/B prompts at 384 tokens, `--mtp 4`
  decodes at 42.59 tok/s with 3.004 tokens per round, against 31.36 for plain decode in the same session (measured:
  probes:runs/2026-12-29-SHA-775-tbt-mtp4-p0 to -p7 and tbt-plain-p0 to -p7, sparkforge `510ed78`, token-by-token
  ingest; 7 of 8 MTP runs and 6 of 8 plain runs quiet by `env.txt`). vLLM's 51.60 on the same suite is still 21%
  ahead. The round trace (measured shares with PDL overlap removed, probes:SHA-775-mtp/round-shares.txt; `cpu_shared:
  yes` from nsys itself, so planning only) splits a 73.3 ms round as: verify width kernels and accept 45.95 ms (62.7%;
  `moe_mixed_gate_up_m5` alone 13.7 ms), the four draft `lm_head` reads 16.28 ms (22.2%), the per-row verify kernels
  5.96 ms (8.1%), the rest of the drafts and the catch-up 4.06 ms (5.5%), `state_select` 1.02 ms (1.4%). Against the
  model above: a draft costs about 5.1 ms (16.28 + 4.06 over 4; modelled 4.9), the per-row rest about 1.2 ms a row
  (modelled 2.0), and the in-graph width-5 verify about 46 ms with `lm_head_m5` (modelled 48.76 as an isolated sum).

  **The same round with SHA-1432's kernels (2026-12-30).** Two traces a side on one prompt, 64 greedy steps, `main` `dcf30e1` against `9e443b9`,
  same output ids (measured: probes:runs/2026-12-30-SHA-1432-round-before-1, -before-2, -after-1 and -after-2, table in
  probes:SHA-1432-verify-width/results/round-table-2026-12-30.md; `cpu_shared: yes` from nsys itself, so planning only). The median pass
  went from 50.0 to 45.9 ms and the round from 73.2 to 68.7 ms. In mean exclusive ms a round: MoE gate/up 13.90 to 12.95, MoE down 6.75 to 6.11,
  `gdn_in_proj` 7.69 to 7.21, `gdn_out_proj` 3.04 to 2.67, `hc_up` 3.17 to 2.92, `qsa_o_proj` 1.02 to 0.85, the router 1.43 to 1.27. The
  one-token `gdn_recurrence`, unchanged and still launched five times a layer, went from 4.22 to 3.70: exclusive time gives an overlap to the
  kernel that started first, so part of a neighbour's saving shows up there (inference).
  AL(4) on our drafts is 3.00, within 1% of vLLM's 3.03 (sampler.md).

  **The drafts on the 4-bit `lm_head` copy (SHA-1484, 2026-12-30).** Same 8 prompts, both heads in alternating order at `55547ff`, which lacks SHA-1432's
  kernels: 42.59 to 49.52 tok/s, 75.3 to 64.6 ms a round, 3.004 and 3.010 tokens a round, ids equal to plain decode's with both (measured:
  probes:runs/2026-12-30-SHA-1484-tbt-on-p0 to -p7 and -tbt-off-p0 to -p7). `gpu_shared: no` in all 16; `cpu_shared: yes` in 7, from readings
  that ended at least 30 s before the run did, before its 6 to 13 s of decode. In the trace the four draft heads go from 16.28 ms (SHA-775's trace)
  to 6.35 and no other group moves by more than 0.05 ms (measured shares, planning only: probes:runs/2026-12-30-SHA-1484-round-nsys). vLLM's round on
  the suite averages 62.0 ms (measured, AL over tok/s of 16 requests: probes:SHA-884-dflash2-acceptance/results/run1/mtp4-live.json).
  With SHA-1432's kernels as well, the round is 60.8 ms (next paragraph).

  **k = 3 is best on average (SHA-884, 2026-12-30).** `generate --token-by-token --mtp 2`, `3` and `4` on the same 8 prompts, the order rotating by prompt, at
  `f9eb3e1` with the 4-bit draft head and SHA-1432's kernels (measured: probes:runs/2026-12-30-SHA-884-count-k2-p0 to -k4-p7, table in
  probes:SHA-884-draft-count/README.md): 51.58 / 53.27 / 52.59 tok/s, 46.7 / 53.9 / 60.8 ms a round, 2.368 / 2.765 / 3.010 tokens a round, ids equal
  to plain decode's in all 24. `gpu_shared: no` in all 24; `cpu_shared: yes` in 7, from readings that ended before decode began. A draft and
  its verify row cost about 7 ms (the difference between the rounds). By prompt the best k is 4 on both math prompts and one code prompt, 3 on the
  other code prompt, 2 on the four prose and chat prompts; the best k for each prompt after the fact gives 55.09. The estimate made before
  the runs, 52.6 / 53.9 / 52.7 from the acceptance above and an assumed 7.5 ms, had the order of 3 and 4 right and was within 2%.
  **Settled by SHA-1545 (PR #265, 2027-01-01):** on DFlash2, a replay of recent-acceptance switching gained only +1.5%
  over fixed 5 drafts, whereas choosing 2, 4, 6 or 7 drafts per round from the drafter's own selector confidence gained
  +8.0% in replay and +7.8% / +10.3% live (measured: probes:SHA-1545-draft-scores/README.md), now shipped as the default
  `--drafts auto`.

  **One recurrence launch a pass (SHA-1493, PR #250, 2026-12-30).** The same 8 prompts, `f9eb3e1` against `e8149f9`, same ids: at k = 4, 52.39 to 55.26 tok/s and
  61.00 to 57.86 ms a round; at k = 3, 53.27 to 55.84 and 53.9 to 51.4 (measured: the newest probes:runs/ directory of each SHA-1493-tbt label, all `no` on both
  shared lines except k = 3 on prompt 5, from a reading 92 s before the end of the run; the k = 3 before side is the paragraph above). k = 3 is 1% ahead; without prompt 5
  the two tie. The best k by prompt is as above for 3 against 4; k = 2 was not timed on this build.

  **QSA verify attention in one launch (SHA-1315, PR #247, 2026-12-30) and cache-only MTP prefill (SHA-1433, PR #240,
  2026-12-30).** `qsa_sparse_attention_rows` cut 5-row verify QSA attention at 4K from 178.1 to 43.1 µs/layer (~1.6 ms
  per round over 12 layers; measured: probes:runs/2026-12-30-SHA-1315-nsys-mtp4-4k-branch, `-s2-base`,
  [qsa-attention.md](qsa-attention.md)). `engine::mtp_blocks` cut MTP prompt setup from 4,522.7 to 53.7–54.1 ms at 16K
  and 1,120.0 to 13.5–14.3 ms at 4K, leaving MTP TTFT 2.5–2.7% above plain decode (measured at `2f4c448`,
  `gpu_shared: no` and `cpu_shared: no`: probes:runs/2026-12-30-SHA-1433-final-*).

  **DFlash2 and `--drafts auto` (SHA-884 PR #258, SHA-1545 PR #265, SHA-914 `28d236a`, 2026-12-31 to 2027-01-02).**
  DFlash2 with a fixed 5 drafts reached 63.78 tok/s on the 8 A/B prompts (`ba47f7f`, probes:SHA-884-generate/logs).
  With `--drafts auto` merged and default (PR #265, choosing 2/4/6/7 drafts → M = 3/5/7/8 verify widths per round),
  `SHA-914` at `28d236a` measured **70.02 tok/s** on the 8 A/B prompts (vs vLLM 60.91) and **68.94 tok/s** on the 6
  real 4K/16K tasks (vs vLLM 60.82), all runs `gpu_shared: no` and `cpu_shared: no` (measured:
  probes:SHA-914-final-bench/results-28d236a.md).

  **The MTP layer's own GEMVs**, cold-L2 isolated medians in µs (GB/s) at M = 1 / the catch-up width / 8 (measured:
  probes:runs/2026-12-29-SHA-775-mtp-kernels-bench-3 (sparkforge `7851da7`, spark-5, CUDA 13.0.88, `gpu_shared: no`, `cpu_shared: no`, 0 failing rows)): `gemv_mtp_fc_embedding` 57.0 (230) / 67.4 (194, M = 5) / 81.2 (161); `gemv_mtp_fc_hidden` 55.5 (236) /
  63.4 (207, M = 4) / 91.3 (144); `gemv_mtp_qsa_in_proj` 289.8 (246) / 300.4 (238) / 323.3 (221); `gemv_mtp_qsa_o_proj`
  131.8 (239) / 154.2 (204) / 216.4 (145); `gemv_mtp_hc_up` 29.9 / 32.4 / 36.3; `gemv_mtp_hc_down_inject` 31.3 / 35.5 /
  40.2; `gemv_mtp_hc_down_final` 30.9 / 34.9 / 40.3 (the three mixers 26.6–26.9 µs PDL-chained at M = 1). The MTP
  layer's MoE with the BF16 shared expert: 162.2 µs at M = 1 over recorded routes; 440.2 µs at M = 5, 1.84× faster
  than 5 single rows (811.0), and 759.9 µs at M = 8 (1.74×). `gemv_lm_head_m5` 4,092.3 µs (233 GB/s).
- **How often does `--drafts auto` verify M = 7 or M = 8 rows, and does tensor-core MXFP8 pay on that mix?
  (`SHA-1636`, `SHA-1313` promoted to `Soon`.)** In stage 3 of `SHA-1313`, tensor-core `gdn_out_proj` saved
  1.10 ± 0.09 ms and `gdn_in_proj` 0.38 ± 0.09 ms (48-layer pass) at M = 8 against noise at M = 5–6 (measured:
  probes:SHA-1313-mxfp8-tc-gemv/README.md). Now that `--drafts auto` (SHA-1545, PR #265) actively verifies M = 7 and
  M = 8 rows on high-confidence code and math rounds, `SHA-1313` is promoted to `Soon` and `SHA-1636` tracks auditing
  the M = 7/8 share from recorded `--drafts auto` runs. Decision experiment: measure the M = 3/5/7/8 round distribution
  across the 8 A/B prompts and 6 long tasks (`SHA-1636`); if the M = 7/8 share makes the projected round-time gain worth
  building, time M = 1 and M = 7 (and `gdn_out_proj` + `gdn_in_proj` together) in the chained pass before implementing
  `SHA-1313`.

## Measuring a verify GEMV on GB10

1. `verify <config> --bench --verify-rows 2,3,4,5,6,7,8` checks and times M = 2..8 rows per kernel (merged in PR #160,
   SHA-979: each variant passes against the M = 1 kernel). Rotate weights out of L2 as at M = 1 (at least 8 copies of a
   43.5 MB matrix), and time real scale bytes for quantised formats ([gemv-m1.md](gemv-m1.md#measuring-a-gemv-on-gb10)).
2. Check bits, not only tolerance: each row of an M = k + 1 launch must equal the M = 1 launch on that row bitwise,
   because the spec makes greedy output identical with speculation on and off (design.md decision 8).
3. Report bytes the way SHA-979 asks: dense weights once per step whatever M; experts as U × per-expert bytes, with
   the U and the route source (recorded routes, not uniform draws).
4. Compare against a same-session M = 1 run of the same kernel, and save the run with `tools/save-run.sh <ticket>
   <label> -- verify <config> --bench --verify-rows 2,3,4,5,6,7,8` from a checkout synced by `tools/spark-sync.sh`.
5. A full-model verify step uses `generate --mtp K` (SHA-775) or `generate --drafter <dir>` (SHA-884; `--drafts auto`
   default since SHA-1545). Cite only spark-5 runs whose `env.txt` records `gpu_shared: no` and `cpu_shared: no`, and
   evaluate speculative speeds on the 8 fleet A/B prompts or the 6 real 4K/16K tasks (`probes:SHA-884-generate/long.json`),
   never on repeated-passage prompts. Trace with `PROFILE=nsys`, then `byte_budget.py` and `window_rank.py` from
   sparkforge-probes. A full-model run stops the spark-5 Flash Next lane (`:8112`); ask the user before every stop.
