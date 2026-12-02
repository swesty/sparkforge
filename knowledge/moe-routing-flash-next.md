<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# MoE routing on Flash Next

Last checked: 2026-12-02. Labels and source names are defined in [README.md](README.md).

How Qwen3.8 Flash Next's router actually picks experts, measured, because a grouped MoE kernel for more than one token
row (MTP verify, M = 2..5) reads each distinct expert once, and its bytes depend on how many distinct experts a window
of tokens touches. The model: 48 MoE layers plus an MTP layer, 512 routed experts, top 10, one shared expert.

## Distinct experts per window (U)

U is the number of distinct routed experts one layer touches across M consecutive tokens. The model bounds it between
10 and 10 × M; independent uniform routing would give the last column.

| M | sparkforge, prompt text (2,269 tokens) | sparkforge, greedy output (511 tokens) | sparkforge, all 2,780 | gb10-kernel-lab live vLLM routes, layers 0–47 | independent uniform |
|---|---|---|---|---|---|
| 2 | 16.9 | 16.6 | 16.9 | 17.2 | 19.8 |
| 3 | 22.9 | 22.4 | – | 23.5 | 29.4 |
| 4 | 28.4 | 27.7 | – | 29.3 | 38.8 |
| 5 | 33.4 | 32.6 | **33.3** | **34.6** | 48.1 |

How known: measured. sparkforge: probes:SHA-979-expert-overlap/README.md and `summary.md`, run
probes:runs/2026-12-02-SHA-979-expert-overlap (spark-5, sparkforge `e408b28` plus a measurement-only patch that dumps
each layer's `expert_ids`; one chat prompt of prose and Rust, then 511 greedy tokens). Lab: the same probe's
`lab-summary.md`, from lab `data/moe-routes/` at `3db2591` (router choices captured inside vLLM/b12x during one
14,568-token real-text prefill on spark-5, lab:REPORT.md §13.11).

- **Neighbouring tokens share about 3 of their 10 experts:** 3.1 (prompt) to 3.4 (greedy) in sparkforge, 2.8 in the
  lab routes, against 0.2 for independent routing (measured, same sources).
- **Layers differ.** Layer 0 is near uniform (45–46 at M = 5 in both sources); layers 15, 16, 31, 32, 39 and 40 sit at
  25–27 on greedy output. Per layer, the two sources agree: Pearson r = 0.87 across the 48 layers at M = 5 (measured).
  That is weak evidence that sparkforge's router picks the experts vLLM's does; it is not a parity test.
- **The MTP layer touches more:** 39.4 at M = 5 in the lab routes. Drafts run it at M = 1, so it does not enter a verify
  step's U (measured; the layer numbering is an assumption stated in the probe README).
- **Text type barely matters** on what was measured: prose (33.8), code (33.2) and greedy output (32.6) agree within
  1.2 experts at M = 5.
  Chat, JSON and non-English text were not covered.

## Expert skew

- **At decode, the 10 most-picked experts of a layer take 23.7% of greedy-output picks**, against 2.0% for uniform
  routing (measured: probes:SHA-979-expert-overlap/summary.md).
- **In a 4,096-token prefill chunk**, as medians over 147 full chunks: the busiest expert gets 1,980 rows (range
  670–4,093), 462 of 512 experts get at least one row (range 357–500), and the top 10% of experts take 53% of
  token-expert pairs (range 26–75%) (measured: lab:REPORT.md §13.11). b12x's tuner uses synthetic `shared_N` routes that look nothing like this.

## What it means for kernels

- **Verify-step bytes.** With the planner's 132.7 MB per expert across 48 layers, a verify step at U = 33 reads about
  10.4 GB (4.4 GB routed plus 6.0 GB of everything else) against 7.34 GB for one token, and 12.4 GB at the uniform 48.1
  (unverified arithmetic from measured U, probes:SHA-979-expert-overlap/README.md).
- **Bench routes should look like real routes.** A bench that draws experts uniformly overstates U at M = 5 by about
  44% against sparkforge's 33.3, or 39% against the lab's 34.6, and understates skew (unverified arithmetic from the
  table above). For M = 1 timing it does not matter, since each expert is read once per token.
- **Rejected drafts raise U.** Consecutive greedy tokens stand in for a verify window only when every draft is
  accepted. After a rejection the later input tokens are wrong tokens whose routing correlates less with their
  neighbours, so a real verify step with rejections should sit between these numbers and the uniform column
  (unverified; re-measure with MTP running).

## Limits of the measurement

One prompt, one 511-token output, one checkpoint snapshot (`6909a5bed089`), one lab prefill. The dump adds 48
synchronous device reads per replay (decode 17.06 tok/s with it on), which does not change routing.
