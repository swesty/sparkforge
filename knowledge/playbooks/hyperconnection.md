<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# Playbook: HyperConnection mixer (HC down and up GEMVs)

Updated 2027-01-02 (no new search of published work): reconciled with sparkforge `HEAD` `7b36968` — PR #266 (SHA-1597, merge `2a15a36`), PR #270 (SHA-1621, merge `7b36968`), `forms-bench.txt`, and open follow-ups (SHA-1635, SHA-1620, SHA-1632, SHA-976).
The layer's two mixers that store their streams once added 2027-01-02 from SHA-1621's runs (sparkforge `77d5d76` to `7b36968`; no new search of published work).
Prefill counters and the tiled-stream rows added 2027-01-01 from SHA-1597's runs (sparkforge `96f5b1f` to `e5de448`; no new search of published
work).
The MTP blocks' mixer added 2026-12-30 from SHA-1433's runs (sparkforge `9eb1738` to `2f4c448`; no new search of published work).
MTP row added 2026-12-29 from SHA-775 and SHA-1433's runs (sparkforge `aa5fe9b`; no new search of published work).
Last checked: 2026-12-29 (the width kernels at M = 2..8, SHA-1432, at sparkforge `48e8646`; the same day the one pass became the
default after SHA-1430's accuracy benchmark, run at sparkforge `5dd96cc`; no new search of published work); before that
2026-12-28 (the one-pass prefill mixer, SHA-1380, measured on its branch over sparkforge `aa1f0c4` and `2fe09fd`; published
prefill work searched again; the same day: a 12-bit up kernel, timed as a prototype against `HC_UP` as of sparkforge `3145b6c`, SHA-1426;
published work searched 2026-12-25 to 2026-12-28; before that, the same day: the split down width kernels, M = 2..8, SHA-1336, measured on
its branch over sparkforge `ddcbba7`; no new
search of published work; before that 2026-12-27: the prefill mixer, measured at sparkforge `2906e72`, SHA-1360; published prefill work searched
2026-12-04 to 2026-12-27; before that 2026-12-25: the 12-bit down width kernel, M = 2..8, measured on the SHA-1322 branch at sparkforge `1771199`;
published work looked up 2026-12-21 to 2026-12-25 in SHA-1322's planning check; before that 2026-12-21: the 12-bit
down kernel under `--bf16-storage bf12` measured at sparkforge `8ebe170`, SHA-916; before that 2026-12-04: sparkforge `a1d00b9` plus SHA-941's PDL-chained `verify --bench` rows, whole-rotation graphs at
`b5731e4`; the up kernel's launch-shape causes tested; published work looked up 2026-12-02 to 2026-12-04). Labels and source names are
defined in [../README.md](../README.md); hardware numbers are in [../gb10.md](../gb10.md).

**Scope:** Flash Next's HyperConnection (HC) mixer, which mixes the 4-stream residual (4 × 2,560 BF16 values per
token) before every attention block, before every MoE block and once at the end: 97 mixers per token. Each mixer is
two kernels (code: `HC_DOWN`, `HC_UP` in `src/codegen.rs`; `plan_gemv_hc` in `src/plan.rs`):

- `gemv_hc_down_inject` (96 per token): the pending combine `bf16(state + 2 sigmoid(inj / 4) block_output)`, the
  grouped Gemma RMSNorm of each 2,560-wide stream, and the merged down GEMV, 320 low-rank rows plus the next mixer's 4
  injection rows (324 × 10,240 BF16, 6.6 MB). Since PR #90 it runs one CTA of 320 threads per output row, with no
  stream partials, counters or merge (code: `HC_DOWN`; spec: `openspec/specs/kernel-codegen/spec.md`, "The
  HyperConnection down kernel combines, normalizes and projects").
- `gemv_hc_down_final` (1 per token): the same without injection rows (320 × 10,240).
- For M = 2..8 tokens (`--verify-rows`; `generate --mtp` runs M = K + 1) the down is two kernels: `hc_down_pre_m<M>`, one CTA per token
  and stream, combines and normalizes, and `gemv_hc_down_inject_m<M>` or `gemv_hc_down_final_m<M>` takes the dot
  products (code: `HC_DOWN_PRE`, `HC_DOWN_ROWS`; SHA-1336). Since SHA-1432 the down and up width kernels sum all tokens
  and streams together, and at M = 8 a down block takes two output rows.
- `gemv_hc_up` (97 per token): scaled SiLU of the 320 down outputs, the up GEMV (10,240 × 320 BF16, 6.6 MB), sigmoid
  and the gated mean over the 4 streams, with the gate logits kept in registers.
- `hc_mixer` is `verify`'s row for one down and one up launch back to back, not a separate kernel.
- `hc_prefill_combine_down` (plus `hc_prefill_combine_down_skip` and `hc_prefill_combine_down_two` since SHA-1621),
  `hc_prefill_up` / `hc_prefill_up_mx8`, and `hc_prefill_unpack` (12-bit weights) or `hc_prefill_repack` (BF16 weights) run
  the mixer over a prompt chunk of up to 16,384 tokens by default (code: `src/codegen.rs`, `src/hc_prefill.rs`).
  `--hc-exact` (and the MTP layer's prompt blocks) keep the two-kernel `hc_prefill_combine` and `hc_prefill_down` in place of
  `hc_prefill_combine_down`. They have their own section, "Prefill"; every other section is about decode.

General GEMV lessons live in [gemv-m1.md](gemv-m1.md); this page holds what is specific to the mixer.

## The limit

Each mixer reads 13.2 MB of BF16 weights, so the mixers read 1,283.2 MB per token, 17.5% of the step's 7,337 MB (code:
the planner's byte count, `docs/performance.md` §2). Each launch is a 6.6 MB GEMV. A streaming probe reads 6.6–6.7 MB
in one cold launch inside a CUDA graph at 258.8–261.0 GB/s, about 25.5 µs (measured:
probes:SHA-916-decode-byte-budget/README.md §3 and `hcdown-shape/README.md`), so about 25 µs per launch, 50 µs per
mixer, is the practical floor (unverified: a GEMV with its epilogue may not reach the probe's rate).

The ticket bar is **61.9 µs per mixer = 1.15 × 13.2 MB / 245 GB/s** (SHA-769). The HC floor is 1,283.2 MB per step:
**4.89 ms at 262.6 GB/s** (4.70 ms at the 273 GB/s spec). How far the HC kernels sit above it depends on whether
kernels overlap. Node-level traces of `generate` at position 4096, all on the same prompt; main's two in one lane stop
on 2026-12-03 (measured: probes:runs/2026-12-03-SHA-1027-hc-pdl-nsys-4096, probes:runs/2026-12-03-SHA-1027-hc-nopdl-nsys-4096
and probes:runs/2026-12-01-SHA-915-nsys-node-4096, computed by probes:SHA-1027-hc-over-floor-main/hc_over_floor.py into
`hc-over-floor-cd51327.txt`):

| build | step | HC kernels | HC over the 262.6 floor (273) | windows holding HC, over their floor at 262.6 (273) |
|---|---|---|---|---|
| `b5efc54`: stream-split down, no PDL (2026-12-01) | 34.32 ms | 6.11 ms start to end | **1.23 ms** (1.41, SHA-941's "1.4 ms") | 4.23 ms (4.84) |
| main `cd51327`: one-row down, `--no-pdl` | 34.12 ms | 5.97 ms start to end | **1.08 ms** (1.27) | 3.98 ms (4.60) |
| main `cd51327`: one-row down, PDL on (as shipped) | 33.36 ms | 5.18 ms charged; 9.12 ms start to end | **0.29 ms** charged (0.48); see below | 3.53 ms (4.15) |

- **Without overlap the figure is exact.** With plain graph edges each kernel's start-to-end time is its own, so main
  without PDL is 1.08 ms over, 0.14 ms less than `b5efc54`. Each figure comes from one trace with no repeat. Earlier 4K
  steps spread by 0.15 ms between runs (item 5), so the 0.14 ms difference is not shown to be real.
- **Under PDL no HC-only figure is a measurement.** Start to end (9.12 ms) includes time each HC kernel waits at its PDL
  gate. The charge (the time each launch extends the step, 5.18 ms) is one way to split the overlap: it credits an HC
  kernel's weight loads issued before its wait to the kernel before it, and charges the HC kernel for a successor's
  prefetch that slows it. So 0.29 ms is an attribution, not a bound.
- **The unit that does not depend on attribution is the window.** The 97 windows per step holding an HC kernel
  (windows fixed from the PDL trace as in `window_rank.py`) also hold `moe_mixed_down` and the DeltaNet chain: 4,241 MB,
  a 16.15 ms floor at 262.6 GB/s. They take 19.69 ms with PDL, 3.53 ms over, against 3.98 ms without PDL and
  4.23 ms at `b5efc54`. That includes the non-HC kernels' own excess.
- **Sizing:** at the same bytes and with plain graph edges (`--no-pdl`), a faster HC kernel gains at most its excess:
  1.08 ms per step if it reaches 262.6 GB/s, 1.27 ms at 273 GB/s. Under PDL the trace gives no range for an HC
  change's gain: 0.29 ms and 3.53 ms are trace metrics, not bounds. A change that only shortens weight loads already
  hidden behind the previous kernel gains nothing while the step's critical path stays the same (item 5 under "What
  the measurements say": about 2 µs faster in `verify`, 4K step unchanged). The windows' 3.53 ms also includes the MoE
  and DeltaNet kernels' own excess, which a faster HC kernel has not been shown to recover. Under PDL, size an HC
  change by the 4K step time alone: base and change runs interleaved in one session and judged on their paired
  differences ([../README.md](../README.md), "Reading the numbers"). Item 5's 0.15 ms is two base runs either side of
  one change run (A-B-A): a drift check with one pair, not a paired measurement. A change that removes HC bytes
  lowers the floor itself by the bytes removed / 262.6 GB/s, which is larger (see "Fewer HC bytes?").

The two kernels cannot be one without a grid-wide barrier: every up output needs every down output (code:
`openspec/changes/archive/2026-11-28-add-hyperconnection/design.md`, decision 1).

## Current best on GB10

The first four rows are main before PR #90: both down rows are the stream-split kernel PR #90 replaced, kept as the
one-row kernel's baseline; `gemv_hc_up` has not changed since. Isolated numbers are `verify --bench` over at least 8 rotated weight copies, at main `835712a` (measured:
probes:runs/2026-12-01-SHA-baseline-main-835712a-qwen3.8-flash-next-nvfp4/output.txt). Graph numbers are the
node-level trace at position 4096, sparkforge `b5efc54`, no PDL (measured: probes:runs/2026-12-01-SHA-915-nsys-node-4096,
with probes:SHA-916-decode-byte-budget/budget-sha915-4096.md). Percentages are of 262.6 GB/s.

**Stale since SHA-1341 (2026-12-25):** the plain (not PDL-chained) times on this page read up to 6% too fast. New times: with
BF16 down weights, `gemv_hc_down_inject` 31.2 µs, `gemv_hc_down_final` 30.6 and `hc_mixer` 58.3; with the default 12-bit
rows 33.2, 26.6 and 55.1; `gemv_hc_up` 29.5. The stream-split mixer's 60.8–62.3 µs was probably above its 61.9 µs bar
in most sessions (unverified, not re-timed); today's BF16 mixer is under it. The 12-bit mixer has a smaller budget,
54.1 µs for its fewer bytes, and at 55.1 µs misses it by about 2%. PDL-chained times are unaffected. Every row:
[../bench-timing.md](../bench-timing.md).

| kernel | isolated | in graph | ms per step over the 262.6 floor | How known |
|---|---|---|---|---|
| `gemv_hc_down_inject`, stream-split (before PR #90; 324 × 10,240, combine + norm + GEMV + last-CTA merge) | 30.8 µs, 215 GB/s (82%) | 33.8 µs per launch, 3.24 ms per step, 198 GB/s (75%) | 0.80 | measured |
| `gemv_hc_down_final`, stream-split (before PR #90; 320 × 10,240) | 31.5 µs, 208 GB/s (79%) | 35 µs, 190 GB/s (72%) | 0.01 | measured |
| `gemv_hc_up` (10,240 × 320, SiLU + gated mean) | 29.2 µs, 225 GB/s (86%) | 29.2 µs per launch, 2.84 ms per step, 224 GB/s (85%). Main `cd51327` with `--no-pdl`: 28.5 µs, 2.77 ms per step, 230 GB/s (88%), 0.35 over | 0.41 | measured; main: probes:SHA-1027-hc-over-floor-main/budget-nopdl.md |
| `hc_mixer`, down then up | 61.6 µs, 214 GB/s (81%), against the 61.9 µs bar | about 63 µs (sum of the two rows above) | – | measured; the graph figure is a sum, not a trace of one mixer |
| **One-row HC down, on main since PR #90 (`1338fe6`)** | down 29.1 µs (228 GB/s), final 28.7 µs, mixer 58.2 µs; the old kernel 31.1 µs and 62.6 µs in the same comparison. Rebased onto main, another session: down 31.0 → 30.0 µs (214 → 221 GB/s), final 31.5 → 29.8 µs | 4K step unchanged: 29.95 tok/s against 29.75–29.94 for the PDL base (see "What the measurements say"). Main `cd51327` with `--no-pdl`: down 33.0 µs per launch, 3.17 ms per step, 202 GB/s (77%); final 34 µs, 193 GB/s (73%). With PDL on there is no per-kernel figure; see "The limit" | 0.74 without PDL (down 0.73, final 0.01) | measured: probes:runs/2026-12-02-SHA-941-verify-one-row-down, probes:runs/2026-12-02-SHA-941-verify-rebased-5ff9fab, probes:runs/2026-12-02-SHA-941-hcdown3-*; main: probes:SHA-1027-hc-over-floor-main/budget-nopdl.md |

Across PR #33's runs the mixer measured 60.8–62.3 µs, on days when the Llama `gemv_lm_head` reference read 236–239
GB/s instead of the 245 GB/s the bar assumes, so the mixer meets its bar in some sessions and misses it by up to 0.4 µs in
others (`docs/kernels.md` quotes PR #33's range as 60.9–61.9 µs in Part 2 and 60.8–62.3 µs in Part 4) (measured: PR #33, `docs/kernels.md` Part 4). Compare against a same-session reference.

**PDL-chained, as the decode graph launches them.** `verify --bench` also times each HC kernel, and the mixer, with
its launches captured in one CUDA graph, each behind a programmatic edge from the launch before it (the rows named
`<kernel> pdl`; `time_us_pdl` in `src/verify.rs`). Each launch's weight loads before its wait then overlap the
previous launch's tail. The plain rows stay: they are the back-to-back stream launches this page quoted before.
Each graph holds whole weight rotations, at least 30 iterations, so a replay never starts on copies the previous one
just read (`pdl_iters`): with 12 rotated copies (8 for the mixer) that is 36 launches for a kernel's row and 32
down/up pairs (64 launches) for the mixer's, timed per iteration. The table is two runs on spark-5 at `b5731e4`, both
columns from the same runs (measured: probes:runs/2026-12-04-SHA-941-verify-pdl-rotations-r1, `-r2`):

| kernel | plain | PDL-chained (whole rotations) | floor at 262.6 GB/s |
|---|---|---|---|
| `gemv_hc_down_inject` (6.63 MB) | 29.1–29.8 µs, 222–228 GB/s | **25.8–26.0 µs, 255–258 GB/s (97–98%)** | 25.3 µs |
| `gemv_hc_down_final` (6.55 MB) | 29.3–29.7 µs, 221–224 GB/s | **26.4 µs, 248–249 GB/s (94%)** | 24.9 µs |
| `gemv_hc_up` (6.55 MB) | 28.5–28.9 µs, 227–230 GB/s | **26.6–26.8 µs, 245–246 GB/s (93–94%)** | 24.9 µs |
| `hc_mixer`, down then up (13.2 MB) | 60.0–60.9 µs, 217–220 GB/s | **53.6–53.9 µs, 245–246 GB/s (93–94%)**, against the 61.9 µs bar | 50.2 µs |

Historical: three earlier runs at `094a5eb` used graphs of 30 iterations, which ended part-way through a rotation (the
mixer's 30 pairs ended on copy 5 of 8 and the next replay restarted on copy 0), so a replay could start on weights the
previous one had just read. They read the mixer at 53.1–53.3 µs, 247–248 GB/s, and `gemv_hc_up` at 26.2–26.8 µs;
compare against the whole-rotation rows above, not these (measured:
probes:runs/2026-12-04-SHA-941-verify-pdl-chained, `-r2`, `-r3`).

A kernel chained to itself is not its neighbour in the step: in the graph HC down follows a block's output projection
and HC up follows HC down, so the step's PDL overlap differs. The mixer row chains down and up as the graph does.
So these rows say how close each kernel's own reads come to the floor when its loads may start early; they do not
predict a change's step gain, which still comes from paired 4K runs.

## What the measurements say

1. **The bytes are right; the time is lost to how they are read.** Nsight Compute reads 6.72 MB per down launch and
   6.58 MB per up launch, what the planner says (measured: probes:SHA-916-decode-byte-budget/ncu-summary-b5efc54.txt).
2. **The down kernel's fused prologue and merge cost more than its launch shape.** In a prototype built from the
   generated kernel, back to back in one CUDA graph, cold: the real kernel 31.43 µs; the same partition without combine,
   norm or merge 28.20 µs; one CTA per contiguous 20 KB row, 640 threads, 26.82 µs (247 GB/s). So of the real kernel's
   time, 3.2 µs is the fused combine, norm and last-CTA merge, 1.4 µs the launch shape, and about 1.3 µs the rest of
   the gap to pure streaming (measured: probes:SHA-916-decode-byte-budget/hcdown-shape/README.md). PR #33's prototype
   had reported that skipping the combine and norm saved only about 1 µs; that figure did not include the merge and
   the shape, and is superseded.
3. **Each kernel stalls on memory, with throttled loads and barriers on top.** The down kernel (164 CTAs, 1.14 waves,
   80 registers, 52% occupancy) shows `long_scoreboard` 69.1, `lg_throttle` 17.8 and `barrier` 11.4 cycles per issue,
   and a 30% L2 hit rate (unverified cause: each CTA re-reads its stream's state, block output and norm weights from
   L2). The up kernel
   (320 CTAs, 1.33 waves, 48 registers, 71% occupancy) shows `long_scoreboard` 97.1 and `barrier` 22.4 (measured: ncu
   summary). **Stale for the up kernel:** these are `b5efc54` figures from before PDL. Since PDL phase 2 it holds its
   weight rows in registers before the wait: 69 registers, 3 CTAs per SM, about 2.2 waves (measured: ptxas register count in
   probes:SHA-941-hc-up/README.md), and removing the barrier or the extra waves does not make it faster (see "Tried"). Over the whole step, GB10's GPU metrics show SMs resident all the time but issuing on 6.5–7.7% of cycles
   while HC down overlaps its predecessor (measured: probes:SHA-941-hc-down/README.md, GPU-metrics section).
4. **PDL helps the HC kernels most.** With PDL phase 2, HC down and up load their weight rows into registers before
   `griddepcontrol.wait`. Their critical-path time fell most of any kernel: `gemv_hc_up` −1.33 ms and
   `gemv_hc_down_inject` −0.53 ms per step, offset by `moe_mixed_down` +1.08 ms and `gdn_recurrence` +0.60 ms, for a
   net −0.56 ms per token at 4K (measured: probes:SHA-948-pdl/README.md; PDL merged in PR #89, `a91d498`).
   On the down GEMV alone, chaining launches with PDL is worth about 1.6 µs per launch (26.29 against 27.85 µs), each
   launch's weight loads overlapping the previous launch's tail (measured: hcdown-shape README, follow-up).
5. **An isolated gain on HC down did not reach the step.** The one-row-per-CTA kernel (SHA-941) was about 2 µs faster
   in `verify` and brought the mixer to 58.2 µs, but the 4K step was unchanged: 33.39 against 33.47 ms, inside base's
   0.15 ms spread (measured: probes:SHA-941-hc-down/README.md). In the PDL trace its start-to-end time stayed the same
   (5.76 against 5.74 ms per step) while its early start fell from 3.09 to 2.04 ms per step; its predecessors ran
   faster by about as much (`moe_mixed_down` −0.51, `gemv_gdn_out_proj` −0.42, `gemv_qsa_o_proj` −0.14 ms).
6. **Occupancy was not the reason.** The one-row kernel uses 69 registers × 320 threads, 2 CTAs per SM, against the old
   kernel's 3. Forcing 3 per SM with `__launch_bounds__(320, 3)` (64 registers, no spills) did not restore the early
   start (2.07 ms against 2.04 ms; old kernel 3.11) and left the step unchanged (measured:
   probes:SHA-941-hc-down/README.md, follow-up; patch `launch-bounds-3-per-sm.patch`). The occupancy explanation is refuted.
7. **The overlap-window finding, and its correction.** First inference: the window where HC down overlaps its
   predecessor is DRAM-bound, so its bytes take the same time whichever kernel owns them; the chain from each block's
   output projection through HC down and up moves 2,572 MB per step at 231–233 GB/s, close to `gemv_lm_head`'s
   237 GB/s. Corrected the same day by fixed-window ranking: the DeltaNet window runs at 233 GB/s, but the MoE window
   `moe_mixed_down > gemv_hc_down_inject > gemv_hc_up` (46 per step) runs at 195 GB/s, 977 µs per step over plan at
   235 GB/s, the top row of the whole step, so it is not DRAM-saturated. Both windows moved by less than 18 µs with the
   one-row kernel (measured: probes:SHA-977-window-ranking/README.md, SHA-941 comment of 2026-12-02 12:34). The
   remaining explanation is unverified: `moe_mixed_down` reads no weights before its wait, while HC down does
   ([moe-grouped-gemv.md](moe-grouped-gemv.md), item 5).
8. **A reduction-order change changes greedy tokens.** The one-row kernel sums each stream's squares and each row's
   dot product in a different order, so a value can move by one BF16 ulp; `verify`'s error against f64 is unchanged
   (3.62e-3 in SHA-941's runs; the baseline run and `docs/kernels.md` give 5.06e-3 / 5.1e-3 for the old kernel's
   row), but greedy output differs from the old build from token 11 on the smoke prompt (measured:
   probes:SHA-941-hc-down/README.md). Compare tokens within a build, and expect a reordered kernel to change them.
   Each thread also adds its four streams' dot products before the CTA reduction, so in f32 a large term in one stream
   can absorb a small term in another that the old per-stream partials kept; no fixed order is exact, and real weights
   are not known to hit it (code: `HC_DOWN`; tracked as SHA-1004).

## Prefill: one mixer over a 16,384-token chunk

**One mixer takes 8.4 to 8.9 ms, so 96 mixers take 0.80 to 0.85 s, against 0.73 to 1.0 s for the same work in vLLM on a
GB10** (measured; vLLM from lab:REPORT.md §13.8, a range because its down projection shares a trace row with the MTP
projections). `verify --bench`, cold L2, beside the idle vLLM lane; the 96-mixer figure is one mixer's time times 96, not a
trace of a prefill.

The table is one session, probes:runs/2026-12-27-SHA-1360-hc-prefill-16k-checkpoint and `-bf12`. The same kernels gave 8.88 ms
with BF16 weights and 8.74 with 12-bit ones in a later session (the `-final` runs), so the order of the columns is noise: only
the 28 µs unpack is a known cost of the 12-bit weights.

| kernel | BF16 down weights | 12-bit down weights |
|---|---:|---:|
| `hc_prefill_unpack` (6.6 MB of BF16 weights rebuilt per mixer) | – | 27.9 µs |
| `hc_prefill_combine` | 3.37 ms | 3.38 ms |
| `hc_prefill_down` | 2.75 ms | 2.79 ms |
| `hc_prefill_up` | 2.18 ms | 2.22 ms |
| one mixer | 8.38 ms | 8.69 ms |

- **MXFP8 output (SHA-1457).** The attention mixer's `up` now writes its rows in the MXFP8 that the next GEMM reads (`hc_prefill_up_mx8`):
  2.06 ms against 2.25 for the BF16 form, which also needed a 0.52 ms quantizer after it (measured: medians of 3,
  probes:runs/2026-12-31-SHA-1457-r1-* to `-r3-*`). It writes 1.03 bytes a value instead of 2. Table and registers: [prefill-gemm.md](prefill-gemm.md), "sparkforge MXFP8".
- **Floor.** This three-pass design moves about 93 KB a token, 5.80 ms a mixer and 0.56 s over 96 at 262.6 GB/s
  (arithmetic). SHA-1360's 0.31 s floor assumed `up` finds the streams in L2; it does not.
- **The kernels wait for DRAM.** In the prototype, skipping the matrix products saves nothing, and serving the streams from
  L2 takes `down` from 5.18 to 3.08 ms and `up` from 2.47 to 1.72 ms (measured, one-pass variant:
  probes:SHA-1360-hc-prefill/round2-2.txt). One chunk's streams are 336 MB, 14 times L2.
- **What is left.** The gap to the floor is 2.6 to 3.1 ms a mixer (0.25 to 0.30 s over 96). Removing the third pass needs the norm factor applied after
  the BF16 rounding, which decode does not do. The default does that; the next section has its numbers.

### The one pass (the default since SHA-1430)

**The one pass is faster, and it passed a full accuracy benchmark whose rule was fixed before the runs, so it is the default.**
`--hc-exact` runs the kernels above instead.
`hc_prefill_combine_down` reads the streams once, multiplies `bf16(c + c w)` by the down rows, and scales each stream's sum by
its norm factor at the end. Decode rounds `bf16(c f + c f w)` instead (code: `HC_PREFILL_ONE_PASS`). All numbers are from
spark-5, 16,384 tokens, driver 580.178.04, CUDA 13.0.88.

| | exact | one pass | how known |
|---|---:|---:|---|
| one mixer, 4 alternating pairs | 8.61–8.66 ms | 7.01–7.32 ms | measured: probes:runs/2026-12-28-SHA-1380-hc-one-pass-pairs |
| combine and down | 3.41 + 2.82 ms | 4.70 ms | measured: the same run |
| one mixer, the option as built at `07edfd9`, one run each | 8.90 ms | 7.12 ms | measured: probes:runs/2026-12-28-SHA-1380-option-off-16k and `-option-on-16k-rerun` |
| memory floor of a mixer at 262.6 GB/s | 5.80 ms | 4.52 ms | arithmetic |
| whole prefill, 10 alternating pairs | about 3.03 s | 136.2 ms less (median), faster in all 10 | measured: probes:SHA-1380-hc-one-pass/judge.txt |
| cold 16K prompt to the first token, at `777fcc3` | 2,893 ms | 2,763 and 2,753 ms | measured: probes:runs/2026-12-30-SHA-1430-ttft-exact-1, `-one-2`, `-one-3` |
| KL divergence from decode, median over 256 prompt positions | 2.33e-3 | 1.80e-3 | measured: `judge.txt` |
| top-1 token equal to decode's | 235 of 256 | 240 of 256 | measured: `judge.txt` |

- **It passed the accuracy rule (SHA-1430).** Both versions answered the same questions once, greedily. The one-sided 95% upper
  bound of the drop (Tango's paired score interval) had to be under 1.5 points on GSM8K and 3.0 on the long prompts (measured:
  probes:SHA-1430-one-pass-accuracy/judge.txt).

  | questions | exact right | one pass right | only one version right | drop | 95% upper bound |
  |---|---:|---:|---:|---:|---:|
  | GSM8K, 1,319 | 1,267 (96.06%) | 1,263 (95.75%) | 13 and 9 | 0.30 points | 0.94 |
  | 500 prompts of 8,800 to 33,400 tokens | 366 (73.20%) | 376 (75.20%) | 38 and 48 | -2.00 points | 1.06 |

- **The MTP layer's prompt blocks keep the exact kernels (SHA-1433).** Their caches are compared with one position at a time from
  the same streams, on a tolerance of 0.01 of the rms past one FP8 code. On a small random model the one pass made about 2,176 of
  65,536 cached keys and values differ, the farthest 0.0062 past a code; the exact kernels left 66 to 114, the farthest 0.0041
  (measured: probes:SHA-1433-mtp-prefill/logs/tiny-checks-onepass.log, `tiny-checks-replayed.log`, `tiny-checks-exact.log`, `tiny-checks-main.log`). Both pass; whether the one
  pass would lower acceptance on the checkpoint was not measured.
- **That rules out a drop as large as the limits, not every drop.** Answers also change from run to run in either version: asked
  again, 12 of 30 (exact) and 9 of 30 (one pass) were the same text, and copies of a question asked back to back differ too
  (measured: the same directory). The cause is the prefill MoE
  `down`, which adds BF16 values with atomics in no fixed order: with a fixed order 0 of 81 repeats differ, with atomics 81 of 81
  on the small random model, and 0 and 27 of 27 on the checkpoint (measured: probes:SHA-1477-fixed-order-down).
  Whole answers repeat with `generate --repeatable`, 30 of 30 (measured: probes:SHA-1546-repeatable), so use it to compare two versions' text.
- **An earlier test, on 256 positions, failed one of four rules fixed before the run.** The rule asked that the two prefills differ from each other by no more
  than the shipped one differs from decode, as median rms logit difference: 0.2470 against 0.2136. The other three rules passed:
  distance from decode, top-1 agreement and time.
- **That rule was a poor one** (an inference). Two versions can round differently and be equally close to decode, and the rule
  fails them for it. A benchmark should score each version against right answers instead.
- **Sum the squares in groups.** Until 2026-12-28 a thread added a stream's 640 squares one by one. With 16 at elements 0, 8, 16
  and 24 of a stream and 1/256 elsewhere, every small square rounded away. Arithmetic puts the factor's error at 1.90e-5, above
  the 1e-5 limit, and `verify` fails that kernel on this state. The kernel now adds each step's 8 squares first, which bounds
  the error at about 2.7e-6 as long as no square or sum overflows or underflows f32 (arithmetic; 2^64 squared overflows), and passes. It costs no
  time that three alternating pairs can show: one mixer 6.96, 7.04 and 7.03 ms before, 6.97, 7.09 and 7.07 ms after
  (measured: probes:runs/2026-12-28-SHA-1431-old-1 to `2026-12-29-SHA-1431-new-3`; `old-1` had other CPU work beside it).
- **The norm factors need their own limit.** `verify` held them to the BF16 limit of 1/64, and two planted bugs passed: squares
  taken after the norm weights, and a sum taken before the BF16 rounding. They are f32 arithmetic, so the limit is now 1e-5,
  and both fail; the other 15 planted bugs failed before (measured: probes:SHA-1380-hc-one-pass/mutants.txt and
  `mutants-factor-tolerance.txt`).

### Streams in tiles, weights in step order (SHA-1597, PR #266, the default)

**Storing the streams and the down weights in the order the kernels read them takes a mixer from 6.99 to 6.51 ms and a cold 16K prompt's first
token from 2.62 to 2.58 s, with the same output bits (merged in PR #266, `2a15a36`, reviewed head `2b67984`).** Streams that only mixers read lie in tiles,
`[token / 128][stream][column / 32][token % 128][column % 32]`. `combine_down` reads its weights from a scratch copy, `[stream][step][324 rows][32]`, made
before each mixer: by `hc_prefill_unpack` with 12-bit storage, by `hc_prefill_repack` with BF16 (code: `src/hc_prefill.rs`, `src/codegen.rs`).

| 16,384 tokens, `main` `3c060e5` against `e5de448` | `main` | change | how known |
|---|---:|---:|---|
| one mixer, median of 5 alternating pairs, faster in all 5 | 6.99 ms | 6.51 ms | measured: probes:runs/2027-01-01-SHA-1597-pair1-auto-main to `-pair5-auto-change` |
| combine and down | 4.69 ms | 4.38 ms | measured: the same runs |
| up, BF16 and MXFP8 | 2.19 and 2.00 ms | 2.07 and 1.90 ms | measured: the same runs |
| cold prompt to the first token, 3 alternating pairs, faster in all 3 (warm: 2,572–2,591 → 2,533–2,541 ms) | 2,625, 2,620 and 2,635 ms | 2,571, 2,582 and 2,578 ms | measured: probes:runs/2027-01-01-SHA-1597-ttft-main-1 to `-ttft-change-3` |

- **The saving in a prompt matches the mixer's.** 96 mixers times the median pair's 0.47 ms is 45 ms (arithmetic); the cold pairs saved 53, 38 and 57 ms.
- **Mixers beside another stage keep rows.** The PLE stage, the final mixer and the drafter's taps read rows, so those buffers do; a mixer with both
  sides in rows takes 6.86 ms (measured: the same pairs).
- **Why it is faster is an unverified inference.** A step read 64 bytes from each of 128 stream rows and 324 weight rows lying 20 KB apart. Fewer pages and
  contiguous L2 lines are the likely reasons; neither was measured on its own.

### Streams stored once per layer (SHA-1621, PR #270, the default)

**A layer's attention mixer no longer stores its 336 MB of streams, which takes the layer's two mixers from 12.85 to 12.44 ms and a cold 16K prompt's first token from 2.55 to 2.53 s, with the same output bits (merged in PR #270, `7b36968`, reviewed head `53933e4`).**
The MoE mixer reads what the attention mixer read and adds both pending block outputs, rounding to BF16 after each (`hc_prefill_combine_down_skip` and
`hc_prefill_combine_down_two`; code: `src/hc_prefill.rs`, `src/engine/prefill.rs`, `HC_PREFILL_ONE_PASS` in `src/codegen.rs`).

| 16,384 tokens, `main` `28d236a` against `77d5d76` | `main` | change | how known |
|---|---:|---:|---|
| a layer's two mixers, medians of 5 alternating pairs, faster in all 5 by 127 to 695 µs (median 375) | 12.85 ms | 12.44 ms | measured: probes:runs/2027-01-02-SHA-1621-forms1-auto-main to `-forms5-auto-change` |
| two mixers that both store | 12.85 ms | 12.88 ms | measured: the same runs |
| cold prompt to the first token, `28d236a` against `d3c1afd` (`13c9de0`'s `src/`), 4 clean alternating pairs, faster in all 4 by 22–25 ms (warm: 2,494–2,510 → 2,475–2,489 ms; pair 2 excluded because `ttft-main-2` read `cpu_shared: yes`) | 2,539, 2,550, 2,551 and 2,555 ms | 2,516, 2,528, 2,529 and 2,530 ms | measured: probes:runs/2027-01-02-SHA-1621-ttft-main-1, -3, -4, -5 and `ttft-change-1`, -3, -4, -5 |

- **The engine gets about two thirds of the prototype's gain.** The prototype saved 0.56 to 0.65 ms a pair (measured: probes:SHA-1621-skip-stream-writes,
  `skip-2.txt`). One clean bench run of all forms at `13c9de0` (`gpu_shared: no`, `cpu_shared: no`; measured: the same directory, `forms-bench.txt`):
  `hc_prefill_unpack` 24.1 µs, `hc_prefill_combine_down` 4.36 ms (24.9 TFLOP/s), `hc_prefill_combine_down_skip` 2.88 ms (37.7 TFLOP/s),
  `hc_prefill_combine_down_two` 4.91 ms (22.1 TFLOP/s), `hc_prefill_up` 2.03 ms (53.0 TFLOP/s), `hc_prefill_up_mx8` 1.88 ms (57.1 TFLOP/s),
  one tiled mixer 6.46 ms (rows 6.83 ms), and a layer's pair 12.46 ms stored once against 12.78 ms stored twice. In full `verify --bench` at 16K with the lane
  stopped (`d3c1afd`, `gpu_shared: no`, `cpu_shared: no`; measured: probes:runs/2027-01-02-SHA-1621-full-16384-alone), the pair reads 12.86 ms stored once against
  13.12 ms twice (`_skip` 3.08 ms, `_two` 5.12 ms, `combine_down` 4.43 ms). What is left of `forms-bench.txt`'s 12.46 ms pair puts the attention mixer's
  `up_mx8`, which adds the pending output, at about 2.6 ms against 1.88 ms without one (unverified arithmetic from those times; direct timing of that `up` path
  and PR #270's pair check/bench follow-ups belong to **SHA-1632**, and cutting the remaining 336 MB stream re-reads with L2-tiled `combine_down` + `up` belongs to **SHA-1635**).
- **Compile forms; do not pass null pointers.** One kernel that tested `state_out` and `held_block` for null took 4.88 ms in place of 4.40 even where it
  skipped nothing (measured: probes:runs/2027-01-02-SHA-1621-pair1-auto-main to `-pair5-auto-change`). Its spill stores went from 24 to 80 bytes;
  that the spills are the cause is an unverified inference. `hc_prefill_up` has registers to spare, and the same null test costs it nothing when the pointer is null.
- **Layers that a DFlash2 drafter taps still store**, as do `--hc-exact` and the MTP blocks (code: `src/engine/prefill.rs`).
- **Place the chunk's values by bytes times lifetime.** The held inputs live longer, and placing the largest first left 1,569 MB for 1,269 MB live; bytes times lifetime gives
  1,400 MB, against 1,396 before (arithmetic from the plan: `tests/flash_next.rs`).

### Where the one pass loses time in rows (SHA-1597)

Nsight Compute on the kernels before the tiles, launches of the 16,384-token combining mixer, cold L2, at sparkforge `96f5b1f` (measured:
probes:SHA-1597-hc-prefill-ncu, `ncu/main/summary.txt`). The rate and loss columns are arithmetic from the measured bytes and time: the
rate is the DRAM fills over the time, and the floor is the fills at 262.6 GB/s. Writes are left out of both.

| kernel | time | DRAM to L2 | fill rate | over the floor | writes reaching L2 | most stall samples |
|---|---:|---:|---:|---:|---:|---|
| `hc_prefill_combine_down` | 4.87 ms | 493 MB | 101 GB/s | 2.99 ms | 434 MB | 54% in the step's loads (39% waiting for global loads) |
| `hc_prefill_up` | 2.24 ms | 353 MB | 158 GB/s | 0.90 ms | 169 MB | 47% in the products, 28% in the epilogue |
| `hc_prefill_up_mx8` | 2.07 ms | 353 MB | 171 GB/s | 0.73 ms | 84 MB | 49% in the products, 26% in the epilogue |

- **The largest loss is in `combine_down`, and writes explain about half of it.** It stores 336 MB of streams and 86 MB of FP32 partial
  sums (arithmetic from the source). If all 434 MB of its writes go on to DRAM, they take 1.65 of the 2.99 ms at 262.6 GB/s (inference: the
  counters stop at L2).
- **A stall sample is not a saving.** In the prototype, skipping the matrix products saved nothing, and skipping the down weights' loads
  saved about 0.7 ms (measured, wrong results: probes:SHA-1597-hc-tiled-streams, `run-5.txt`). The weights are 6.6 MB and sit in L2, so their cost
  is how scattered the 64-byte reads are (inference; address translation and L2 lines were not separated).
- **262.6 GB/s is out of reach for this access pattern.** A plain copy of the streams that also reads a block output reached 239 to 249 GB/s
  (measured: the same directory, `run-1.txt`, `run-2.txt`).

Designs tried, all prototypes in probes:SHA-1360-hc-prefill/ (whole mixer, median of 7 cold launches):

| design | whole mixer | how known |
|---|---:|---|
| Combine and norm, down, up, first version | 12.7 ms | measured: `run-1.txt` |
| Combine and norm factor, one-stream down blocks, up (`--hc-exact`) | 8.67 ms | measured: `chain-1.txt` |
| **One pass: combine inside down, each stream's sum scaled by its factor at the end (the default, in rows)** | 7.06 ms. The factor lands after the BF16 rounding | measured: `round2-4.txt` |
| One pass that reads its rows twice to keep decode's rounding | 9.57 ms; L2 loses the rows between the walks | measured: `twice-1.txt` |
| Token tiles of 512 and 1,024 tokens, to keep the streams in L2 between kernels | 10.39 and 8.04 ms, against 7.06 to 7.68 for the whole chunk. `up` still reads 318 MB from DRAM with 512-token tiles, against 356 MB | measured: `round2-5.txt`, `fills-1.txt` |
| Row prefetch, up to 256 B a row and stream | 5 to 7% faster; longer runs slow `down` | measured: `round2-3.txt` |

`verify` fails on each of 20 deliberately broken versions of these kernels (probes:SHA-1360-hc-prefill/mutants.txt).

## Tried, and what happened

| change | result | How known |
|---|---|---|
| Two kernels per mixer; down split by stream (grid 41 × 4 of 8 warps), each CTA computing its own stream's combine and norm from L2, weight rows loaded into registers before the prologue; stream partials merged in fixed order by the last CTA to arrive (self-resetting counters) | mixer 60.9–61.9 µs, then 61.5–61.6 µs after rebases; bitwise replay. Replaced by the one-row kernel in PR #90 | measured: PR #33 |
| Up kernel: one warp per output, all 4 rows' loads issued before the SiLU; 16 warps per block against 8 | no difference between 8 and 16 | measured: PR #33, archive design decision 3 |
| Down kernel without the combine and norm (PR #33 prototype) | about 1 µs saved; superseded by the 3.2 µs split in item 2 | measured: PR #33 |
| One CTA per contiguous row (324 × 640), bare GEMV | 26.82 µs, 247 GB/s against the real kernel's 31.43 µs, 211 GB/s | measured: probes:SHA-916-decode-byte-budget/hcdown-shape/README.md |
| One-row GEMV with each CTA computing all four streams' combine and norm itself, 320 / 640 / 1,024 threads | 30.08 / 30.32 / 37.46 µs; no better than a separate pre-pass with plain launches (30.01 µs). Unverified cause: each CTA re-reads about 80 KB from L2, 26 MB in all | measured: hcdown-shape README, follow-up |
| Separate combine-and-norm pre-pass (4 CTAs, 1.27 µs alone), then the one-row GEMV launched with PDL | **28.15 µs, 236 GB/s**, 3.7 µs (12%) faster than the real kernel's 31.84 µs in the same runs; bit-identical `state_out` and `norm_out` | measured: hcdown-shape README, follow-up (`prologue.cu`); against the old 41 × 4 kernel with plain launches. Built in sparkforge: see the pre-pass row below |
| One-row HC down in sparkforge (combine and norm still fused, one CTA of 320 threads per row, no merge or counters) | isolated 31.1 → 29.1 µs, mixer 62.6 → 58.2 µs; 4K step unchanged; greedy tokens differ. **Merged in PR #90** (`1338fe6`) for simplicity, not speed | measured: probes:SHA-941-hc-down/README.md; code: `HC_DOWN`, `plan_gemv_hc` |
| Same, with `__launch_bounds__(320, 3)` | 64 registers, 3 CTAs per SM; isolated unchanged (28.7, 29.3 µs; one 41.3 µs outlier), step unchanged | measured: probes:runs/2026-12-02-SHA-941-verify-one-row-3-per-sm, probes:SHA-941-hc-down/README.md |
| Up kernel launch shape (SHA-941): (w) warp-local SiLU, no CTA barrier; (f) a warp's 4 rows flattened to 5 16-byte chunks per lane, 44 registers, 1.33 waves; (f2) as (f) with 2 outputs per warp, 160 CTAs, one wave | plain 30.01 / 29.99 / 31.08 µs against the real kernel's 29.90; PDL-chained 28.35 / 28.08 / 28.65 against 27.72 (236.4 GB/s). None faster; all outputs equal the real kernel's. The barrier, uneven lanes and wave tail are not where the time goes | measured: probes:SHA-941-hc-up/README.md (medians of five runs, emitted from main `df25795`) |
| Pre-pass in sparkforge (SHA-941): `hc_down_prepass` (4 CTAs × 320, combine and norm, waits at entry), then a one-row down GEMV of 640 threads on the normalized streams, weights loaded before the wait; against main's fused one-row kernel, both PDL | Probe, PDL-chained: whole mixer −1.21 µs median (17 of 25 rounds), down-only no gain, 320-thread GEMV no gain. `verify --bench`, alternating with main, 3 pairs: `gemv_hc_down_inject pdl` 26.2–26.5 → 25.7–26.0 µs (−0.4 to −0.5 in every pair), `hc_mixer pdl` within spread; plain launches about 1 µs slower, plain mixer 61.4–62.0 µs against the 61.9 µs bar main meets. **4K step, 10 randomized pairs: NO GAIN** (no gain detected), mean d −0.022 ms (p(gain) 0.65), median paired difference at least −0.229 and at most +0.192 ms (one-sided 98.9% sign-test bounds), which include both a gain and a loss. Not adopted | measured: probes:SHA-941-hc-prepass/README.md (patch `prepass-197f7f2.patch`), probes:runs/2026-12-07-SHA-941-verify-ab-\*, probes:runs/2026-12-07-SHA-941-prepass-\*-4096 |
| Lossless 12-bit down weights (`--bf16-storage bf12`, SHA-916): `HC_DOWN_BF12` reads each thread's 32 sign-and-mantissa bytes and 16 exponent bytes (packed by thread, `Layout::ByThread`) before the PDL wait and rebuilds the BF16 bits in registers; 482.9 MB per token in place of 643.6 MB | Bitwise equal to the BF16 down kernel (all three outputs); a wrong base, a wrong escape and a zeroed stream-boundary escape are caught. Against the BF16 kernel in the same run and mode, on escape-free (zeroed) rows rotated over three L2s: inject 23.2 / 29.1 µs plain, 20.2 / 26.6 µs PDL-chained; final 23.3 / 28.7 and 20.4 / 25.8 µs (0.76–0.81 for 0.75 of the bytes); whole mixer 51.6 / 60.5 µs plain and 44.8 / 51.4 µs chained (0.85–0.91 across three runs; × 96 mixers ≈ the step gain). On the check's weights, with 64 escapes in one row, inject is 31.0 µs: one CTA per row, so the slowest row sets the time. 62 registers against 69. **4K step, 6 randomized pairs: GAIN**, 32.00–32.13 → 31.44–31.67 ms (base main with `lm_head` packed), every pair faster by 0.467–0.563 ms (mean 0.499, p = 1/64), same 256 output ids in all 12 runs. A timing-only kernel skipping one stream's loads had gained 0.243 ms. **Merged behind the option; the default (`auto`) since 2026-12-22** | measured: probes:runs/2026-12-21-SHA-916-bf12-hcdown-verify-flash-next-3632696, probes:SHA-916-decode-byte-budget/bf12-hcdown/README.md, probes:SHA-916-decode-byte-budget/hc-bytes; code: `HC_DOWN_BF12` |
| 12-bit down width kernel, M = 2..8 (SHA-1322): `HC_DOWN_ROWS`' 12-bit fill decodes each thread's 32 weights once per launch, before the PDL wait, into the same `uint4 w[4]` of BF16 bits the BF16 width kernel loads; the per-token body is the BF16 one, character for character (the BF16 fill's source is byte-identical to main's) | Every token of all 14 variants has the 12-bit M = 1 kernel's bits (distinct and equal tokens, with and without combine, 211–234 + 74 escapes planted, 64 in one row); a mutation reading each escape one column late fails all four checked variants, naming every token. NVRTC: 85 registers at M = 2, 96 at M = 3..8, 2 CTAs per SM, the same as the BF16 width kernel. Same session, escape-free packed rows against the BF16 width kernel on zeroed rows: inject 27.7 / 34.5 µs at M = 2, 51.9 / 55.7 at M = 5, 77.3 / 79.8 at M = 8; final 27.3 / 34.2, 51.8 / 55.4, 75.7 / 79.9. The intercept falls, the per-token slope does not: 8.3 µs per token (12-bit) against 7.6 (BF16) over M = 2..8. Verify-step estimates under `auto` now sum 11 classes: 47.72 ms at width 5 and 70.81 ms at width 8, against 49.24 / 71.36 ms under checkpoint in the same session | measured: probes:runs/2026-12-25-SHA-1322-widths-auto, `-widths-checkpoint`, `-widths-auto-check`; probes:SHA-1322-hc-down-width (ptxas, mutations); code: `HC_DOWN_ROWS`, `HC_DOWN_ROWS_BF12` |
| Down width kernel split in two, M = 2..8 (SHA-1336): `hc_down_pre_m<M>` (4M CTAs × 320 threads) combines and normalizes each token's streams once, then the row kernel (324 or 320 CTAs × 320 threads) only takes dot products; one barrier in place of two per token, thread m finishes token m. Shared by both downs and both storages | **Adopted.** Every token keeps the M = 1 bits (state, normalized streams, y), launched plainly and PDL-chained; three planted bugs are caught, and a missing wait shows only in the chained check. Both launches together, plain, inject, one run a side: 12-bit 28.9 → 27.4 µs at M = 2, 52.6 → 31.5 at M = 5, 77.0 → 36.7 at M = 8; BF16 35.5 → 32.9, 55.7 → 35.7, 80.2 → 40.7. Slope over M = 2..8: 8.0 → 1.6 µs a token (12-bit), 7.4 → 1.3 (BF16). The row kernel takes 48 registers and 4 CTAs per SM in 12 bits at M = 5, against 96 and 2 before. Prototype, PDL-chained whole mixer, three runs of 15 rounds: M = 5 saves 34.3–35.5 µs, faster in all 45 rounds. SHA-941's M = 1 pre-pass showed no gain in the step, so the verify step must still be measured | measured: probes:runs/2026-12-28-SHA-1336-bench-base-auto, `-bench-split-auto`, `-bench-base-checkpoint`, `-bench-split-checkpoint` (all `gpu_shared: no`), `-mutant-blk`, `-mutant-tok`, `-mutant-wait`; probes:SHA-1336-hc-width-prepass/ |
| Reading a step input through `const T* __restrict__` in a kernel that waits (SHA-1336's prototype) | **Wrong output, rarely.** nvcc emits `ld.global.nc` for such a parameter, and `ptxas` 13.0.88 moved three of those loads above `griddepcontrol.wait` in one variant (M = 2, reading a token ahead), so it read the previous kernel's output before it was written. Leave `__restrict__` off anything an earlier kernel of the step writes; weights may keep it. In the split kernels as built, every step-input load comes after the wait (all widths, both storages, nvcc and NVRTC with driver 580.178.04). No kernel shipped at `662868b` had a load between the signal and the wait; `moe_mixed_gate_up*` signals after its wait, and the scan does not cover it | measured (compiled code): probes:SHA-1336-hc-width-prepass/ (`pdl_order.py`, `loads.py`, `scan-built.sh`) |
| The up kernels reading `down` and `normed` through `const bf16* __restrict__` with every load after the wait (`HC_UP`, `HC_UP_ROWS`; SHA-775's MTP prefill at 8 rows, SHA-1433's check) | **Wrong output with the load in place.** At SHA-1433's tiny chunk shape (hidden 512, low rank 32), `gemv_mtp_hc_up_m8` in a group of 8 differed from one row at a time (keys about 0.39 of the rms) in 3 of 3 runs with `__restrict__` and PDL on, and was bit-equal in 3 of 3 for each of `__restrict__` with PDL off, plain pointers with PDL on and plain pointers with PDL off (one source tree, spark-5 job #486). The engine's own build (NVRTC, then driver 580.178.04's JIT) reads `down` after `ACQBULK` at L 32 and L 320, as `LDG.E.U16.CONSTANT` with `__restrict__` and `LDG.E.U16` without, so no load moved. That the `.nc` path returns data the still-running predecessor is writing is an inference (unverified). On the real checkpoint the fix changed no output id and no acceptance figure over 8 prompts, token by token. Since SHA-775 `aa5fe9b` both up kernels take plain pointers; SHA-1466 then gave every other waiting kernel plain step inputs, and replaced `__ldg` on step data, which the parameter audit had missed (`knowledge/gb10.md`, "Measuring on GB10") | measured: probes:SHA-1433-mtp-prefill/logs/up-pdl-matrix-2.log, probes:SHA-775-mtp/jit-hc-up.sh and logs/jit-hc-up.log, probes:runs/2026-12-29-SHA-775-fixed-tbt-* against runs/*-SHA-775-tbt-*; code: probes:SHA-775-mtp/pdl-restrict-audit.txt |
| 12-bit up weights (SHA-1426 prototype, not built): the 4 rows of an output packed together, 1,920 B, same chunk per lane and `fmaf` chain as `HC_UP`. `grouped`: lanes 0–7 decode the 8 tail chunks of each row, as `HC_UP` does. `spread`: each of the 32 lanes decodes one of the 32 tail chunks, partial sums moved by shuffles | **Slower, so not built.** Bits equal to `HC_UP`'s on 96 real matrices and one with planted escapes. PDL-chained behind the 12-bit down kernel, three runs of 15 paired rounds: M = 1 mixer 46.2–48.1 µs with BF16, 50.7–51.5 with `spread`, 54.4–55.4 with `grouped`; none of 45 rounds faster. Up alone 25.1–25.2, 28.0–28.5 and 32.2–33.1 µs. At M = 5 the `spread` mixer loses 7.6–11.1 µs. Cause: see "Open questions" | measured: probes:SHA-1426-hc-up-bf12/README.md (`out2/`) |
| Width kernels that add up all tokens and streams together (SHA-1432): recursive halving sums V values in V/2 + V/4 + .. shuffles, where `warp_sum` takes 5 for each. At M = 8 a down block also takes two output rows and halves the reads of the activations | **Adopted, same bits.** Main → change, µs, medians of three pairs on spark-5: `gemv_hc_up` 31.5 → 30.4 at M = 5 and 35.5 → 31.8 at M = 8; `gemv_hc_down_inject` 30.6 → 28.7 and 36.2 → 32.4. Faster in every pair at every width from 2 to 8, for both. Two rows a block did not pay at M = 6 (27.1 against 26.4 µs in the prototype). The up kernel's gated sum had to be written as the fused multiply-add with an approximate reciprocal that nvcc makes of it, or the bits change | measured: probes:runs/2026-12-29-SHA-1432-r{1,2,5}-{main,wide}; probes:SHA-1432-verify-width/ (`hc/`, `results/spark-5-2026-12-29/hc.txt`) |
| Prefill, one pass: down weights copied into step order before each mixer, and streams in 128-token tiles (SHA-1597) | Prototype, two mixers in a row, 21 alternating rounds: weights alone 0.27 ms a pair (14 of 21 faster), tiles alone 0.58 (18), **both 1.12 (21)**. In sparkforge, 16,384 tokens, 12-bit weights, five alternating pairs: one mixer 6.99 → 6.51 ms, faster in 5 of 5 by 0.39 to 0.68 ms; `combine_down` 4.69 → 4.38, `up` 2.19 → 2.07, `up_mx8` 2.00 → 1.90; cold 16K TTFT 2,620–2,635 → 2,571–2,582 ms (3/3 pairs). Same bits as the row mixer; 10 of 10 planted bugs caught across 14 of 14 unbroken configurations. **Adopted (PR #266, `2a15a36`)** | measured: probes:SHA-1597-hc-tiled-streams (`all-2.txt`, `checks-3.txt`), probes:runs/2027-01-01-SHA-1597-pair1-auto-main to `-pair5-auto-change`, `-ttft-main-1` to `-ttft-change-3` |
| The same with only every second mixer storing the streams (SHA-1621) | Prototype, timed directly against the row above in 120 alternating rounds: 0.56 to 0.65 ms a pair, 107 of 120 faster; control −22 to +4 µs. In sparkforge: 12.85 → 12.44 ms a pair, 5 of 5 faster; cold 16K TTFT 2,539–2,555 → 2,516–2,530 ms across 4/4 clean pairs; 20 of 20 planted bugs caught across 14 of 14 unbroken configurations. Same bits. **Adopted (PR #270, `7b36968`)** | measured: probes:SHA-1621-skip-stream-writes (`skip-2.txt`, `forms-bench.txt`, `checks.txt`), probes:runs/2027-01-02-SHA-1621-forms1-auto-main to `-forms5-auto-change`, `-ttft-main-{1,3,4,5}` and `-ttft-change-{1,3,4,5}` |
| The same in one kernel, with null pointers for what is skipped (SHA-1621) | **Slower in 5 of 5 pairs**, 12.85 → 13.88 ms: `combine_down` 4.40 → 4.88 ms in every mixer. Replaced by compiled forms | measured: probes:runs/2027-01-02-SHA-1621-pair1-auto-main to `-pair5-auto-change` |
| Other prefill down variants (SHA-1597 prototypes): tiles in groups of 16; partial sums reused in a 16-tile buffer; partial sums in warp order; the next block's first rows prefetched | 0.43 to 0.47 ms slower; no gain; noise; slightly slower. None built | measured: probes:SHA-1597-hc-tiled-streams (`run-2.txt` to `run-4.txt`) |
| PDL phase 1 (every kernel waits first) | within 0.3 ms of no PDL, opposite signs; no gain claimed | measured: probes:SHA-948-pdl/README.md |
| PDL phase 2 (HC kernels load weight rows into registers before the wait) | HC up −1.33 ms, HC down −0.53 ms critical path; step −0.56 ms | measured: probes:SHA-948-pdl/README.md |

## Published, not yet tried on GB10

Looked up 2026-12-02. gb10-kernel-lab rows are GB10 measurements of vLLM's mixer, labelled measured, but none is a
sparkforge kernel. No published hyper-connection decode kernel for sm_120 or sm_121 was found; DeepSeek's mHC is a
different mixer (Sinkhorn-constrained), so its kernels are not a direct match.

| technique | source, license, date | reported result | what it would test here |
|---|---|---|---|
| cuBLAS BF16 HC projections at M = 5 (the MTP verify width), weights cycled through 8 copies | lab:REPORT.md §13.4 (gb10-kernel-lab, live vLLM fork) | measured on GB10: down 36.8 µs (187 GB/s), up 28.6 µs (230 GB/s); FP8 weights and activations 15.0 and 9.9 µs plus 4.3 µs of activation quantisation | sparkforge's M = 1 kernels already beat cuBLAS's M = 5 down; the M = 5 HC GEMVs for verify belong to SHA-979 |
| NyoomFloat12: a fixed-length 12-bit lossless BF16 format with escapes for the values its short exponent cannot hold, decoded inside the GEMV | NeurIPS 2026 poster (neurips.cc/virtual/2026/poster/153072) and ICLR 2026 workshop paper (iclr.cc/virtual/2026/10013421); license of any code not checked; looked up 2026-12-25 | its authors report up to 1.21–1.35× on bandwidth-bound decode GEMVs; not on GB10, and no speculative-verify (M > 1) variant | The same family as sparkforge's 12-bit form (`crate::bf12`), which already runs here (SHA-916, SHA-1322). Nothing to port; a reference point for the byte saving |
| 12-bit BF16 storage kept off the HC gate matrices ("GR sites"): "they are read warm behind the prefetcher, where the packed chain's integer work loses" | DGPP (github.com/HawkBearPig/dgpp, Apache-2.0), commit `27c661e20`, 2026-09-19; read 2026-12-28 | its authors' microbenchmark on the real weights; no numbers or GPU in the commit message | Tested here on weights read from DRAM instead of a warm L2: the up kernel loses too (SHA-1426), the down kernel wins (SHA-916) |
| HC weights stored as weight-only MXFP8 (b12x's kernel) | lab:REPORT.md §13.4 | measured on GB10: decode 49.7 → 52.7 tok/s at one stream, about half from higher MTP acceptance in that run, so about 2–3% per step (the lab's estimate); prefill +7%, so not adopted. Logits within noise | Fewer bytes: MXFP8 would cut 1,283 MB to about 660 MB per token (arithmetic, unverified), about 2.4 ms at 262.6 GB/s. sparkforge's planner refuses quantized HC weights today (archive proposal `2026-11-28-add-hyperconnection`); tracked in **SHA-976** (`Soon`) |
| Fused up projection and gated mean, gate logits never written (Triton) | lab:REPORT.md §13.4 | measured on GB10: bit-identical, 1.10–1.14× faster at decode sizes, prefill −3.2% | Already sparkforge's `gemv_hc_up` design (fusion F2) |
| HC normalize split over 256-column slices: 40 blocks per decode row instead of 4, the same partial sums in the same order | TensorFold `202e7e26a` (github.com/ashhart/TensorFold, Apache-2.0), `flashnext_hc.cu` (`fn_hc_normalize_cols`), commit `7ce7737ee`, 2026-10-25 | served one stream 23.83 tok/s against main's 23.58 / 23.66 (host not named in the commit message; TensorFold targets DGX Spark) | The same lesson as item 2: a 4-CTA normalize is too narrow for 48 SMs. Fits the pre-pass design if its 1.27 µs matters |
| Fused BF16 read-out for prompt passes: the down projection forms the normed rows in shared memory, the up projection recomputes them in its epilogue and mixes the streams there; 3 launches instead of 5 | TensorFold `202e7e26a`, `flashnext_hcn.cu`, commits `12233bee5` and `542deb953` (2026-11-20); receipt `docs/receipts/flashnext-readout-fused/README.md` (2026-11-24) | On GB10 by its authors, prefill: time to first token −3.5% / −2.8% / −3.1% at 8K / 32K / 64K (−3.6% at 2,571 tokens), every output byte equal to the 5-launch chain | A prefill design (HC prefill kernels are milestone M7 in the add-hyperconnection proposal). At decode, recomputing the norm in `gemv_hc_up` instead of reading `normalized` saves little: the normalized streams are 20 KB |
| Mix as one low-latency split-K CuTe GEMM (FlashInfer PR #4266) with SiLU, sigmoid, gating and the stream reduction in its epilogues; the combine as a separate split-K kernel for small M | LMSYS blog "Qwen3.8 Flash Next" (2026-08-26), no license stated | measured by its authors on **B300** at M = 4: mix 12.36 → 6.03 µs, combine 4.17 → 2.13 µs; no GB10 numbers | Ideas only: a CuTe sm100 mainloop is tuned for datacenter Blackwell and likely needs `tcgen05`/TMA, which GB10 lacks. The epilogue fusion is already `gemv_hc_up`'s (F2); split-K for small M belongs to SHA-979 (M = 2..5) |
| Decode HC down and up on `mma.sync` tiles over 4-bit affine weights (32-element groups with scale and bias), split K with a separate reduce | TensorFold `202e7e26a`, `flashnext_hc.cu` (`fn_hc_down`, `fn_hc_reduce_act`, `fn_hc_upmix`) | No isolated number published; the receipt above notes the FP4-Local checkpoint's HC weights are BF16, so this path serves requantized checkpoints | The byte lever again, at 4 bits: an accuracy question first (logit agreement), then a kernel |
| GB10 kernel for the mixer's gate projection over a prompt, tile 64 × 32 × 32 | FlashInfer PR #313, Apache-2.0, merged 2026-12-11; read 2026-12-27 | its author's cold GB10 numbers: about 2.8 ms per 16,384 tokens, gate only | Nothing to port: `hc_prefill_up` takes about 2.2 ms and also averages the streams |
| HC prefill in one pass: the inverse RMS applied to FP32 partial sums after the down product, square sums carried over from the previous apply, `1 + norm_weight` folded into the down weights | FlashInfer PR #8944, Apache-2.0, merged 2026-11-06, marked experimental; read 2026-12-28 | for sm100 and sm103; its README leaves model-level accuracy to whoever integrates it | The same order of operations as `hc_prefill_combine_down`, the default. Not tried here: carrying the square sums over, and folding the norm weight into the weights, which moves another rounding |
| FP8 variant of the same kernel | FlashInfer PR #10298; read 2026-12-28 | not compared here | Quantized HC weights belong to SHA-976 |
| The same kernels in SGLang | SGLang PR #40552, closed unmerged; read 2026-12-28 | GSM8K 1,283 of 1,319 before and 1,282 after, one run each | The only published accuracy number found. One run cannot rule out a small loss; SHA-1430 fixed its sample size and rule first, and scored 1,267 (exact) and 1,263 (one pass) |
| HC weights quantized to FP8 for prefill and decode | vLLM PR #72110, Apache-2.0, open on 2026-12-27 | not compared here | Changes the model's stored weights, so it belongs to SHA-976 |

## Open questions

- **Answered 2026-12-29: may prefill apply the norm factor after the BF16 rounding? Yes.** It saves 136 ms of a 16K prefill, and
  on GSM8K and 500 long prompts it stayed inside the accuracy limits fixed first (SHA-1430; see "The one pass").

- **Answered 2026-12-07: should the pre-pass be adopted? No: the paired 4K runs detected no step gain.** Built and
  timed against main (see the pre-pass row in "Tried"): 0.4–0.5 µs faster per `gemv_hc_down_inject` launch in
  isolation, PDL-chained, and no gain detected in the 4K step over 10 randomized pairs (p(gain) 0.65, so NO GAIN by
  the paired rule in [../README.md](../README.md)). From those 10 pairs, the median paired step difference (base minus
  change) is at least −0.229 ms and at most +0.192 ms, each a one-sided 98.9% sign-test bound (the second-lowest and
  second-highest of the ten differences; `paired.py judge`, probes:SHA-941-hc-prepass/step-judge.txt). They bound the
  median, which is the gain only if the gain is the same in every run, and a gain or loss inside them is not ruled
  out. If the isolated saving were fully exposed in the graph with overlap unchanged, 96 launches would give about
  0.05 ms (an estimate, unverified, not a ceiling: the pre-pass GEMV loads weights before its PDL wait, and the
  probe's whole mixer gained 1.21 µs median where the down kernel alone gained nothing, so its overlap in the graph
  may differ).
- **Can L2-tiled `combine_down` + `up` cut the remaining 336 MB stream re-reads in prefill beyond SHA-1621? (SHA-1635)**
  Even with SHA-1621 skipping the attention mixer's 336 MB stream store, one 16,384-token chunk's 4 streams are 335.5 MB (14× GB10's 24 MiB L2;
  arithmetic), so `hc_prefill_up_mx8` still re-reads 336 MB from DRAM after `hc_prefill_combine_down_skip`, and `hc_prefill_up` re-reads 336 MB after
  `hc_prefill_combine_down_two` (code: `src/hc_prefill.rs`). Earlier whole-mixer token-tile prototypes of 512 and 1,024 tokens in rows were slower
  (10.39 and 8.04 ms vs 7.06–7.68 ms; `up` still pulled 318 MB from DRAM at 512-token tiles; measured: probes:SHA-1360-hc-prefill/round2-5.txt, `fills-1.txt`).
  **SHA-1635** tests L2-tiled `combine_down` + `up` over the tiled stream layout (and whether a compiled form of `up` / `up_mx8` for a pending block output
  recovers the ~0.7 ms gap implied by `forms-bench.txt`: ~2.6 vs 1.88 ms, unverified arithmetic). Decision experiment: prototype L2-resident token tiles
  (small enough that a tile's 4 streams plus the 6.6 MB weights and block outputs stay resident in the 24 MiB L2 between `combine_down` and `up`) on spark-5,
  verify DRAM fill reduction with Nsight Compute and paired 16K mixer-pair latency against `HEAD` (`7b36968`, 12.44 ms), and adopt only if both the 16K pair
  and cold 16K TTFT improve.
- **Open prefill and verification follow-ups from PR #266 and PR #270 (SHA-1620, SHA-1632):**
  - **SHA-1620 (final mixer loading unwritten weight rows):** in the one-pass prefill kernels (code: `HC_PREFILL_ONE_PASS`, `HC_PREFILL_UNPACK`,
    `HC_PREFILL_REPACK` in `src/codegen.rs`), `hc_prefill_unpack` and `hc_prefill_repack` leave the `S` (= 4) injection rows of the scratch weight buffer
    unwritten for the final mixer (which has no injection matrix), while `hc_prefill_combine_down`'s load loop still copies all `L + S` (324) rows per step into
    shared memory and feeds them to `mma`, only skipping the final output store when `!injection`. Decision/fix: guard or narrow the final mixer's weight loads
    so no unwritten scratch rows are read (and check with `compute-sanitizer --tool initcheck`).
  - **SHA-1632 (PR #270 pair check/bench follow-ups):** follow-up hardening of PR #270's two-mixer pair checks and benchmarks in `src/verify/hc_prefill.rs`
    (code), including timing `hc_prefill_up` / `hc_prefill_up_mx8` with a pending block output directly rather than inferring its ~2.6 ms time by subtraction
    from `forms-bench.txt`'s pair total.
- **Does the pre-pass shorten the `moe_mixed_down > gemv_hc_down_inject > gemv_hc_up` window in the graph?** Still
  open (diagnostic only: `moe_mixed_down` prefetch already merged in **SHA-995**, PR #126; SHA-1066 was the earlier planning reference).
  SHA-941 measured isolated kernels, the mixer probe and whole 4K steps, not this window, so a shorter window
  offset by timing elsewhere in the step is not ruled out. The window does not decide adoption (the step does), but it
  says where the down-side loss sits. Decision experiment: rank the window in nsys traces of the 4K PDL step for main and for the
  pre-pass build (`git am` probes:SHA-941-hc-prepass/prepass-197f7f2.patch on `a1da23d`), runs interleaved in one
  session; this stops the vLLM lane.
- **Fewer HC bytes? Partly answered 2026-12-21: yes for the down linears, losslessly; MXFP8 weights tracked in SHA-976 (`Soon`).** The 12-bit down kernel reads
  160.6 MB fewer per token and shortened the 4K step by 0.47–0.56 ms in every one of six pairs (see "Tried"). On
  escape-free rows the down kernel takes 0.76–0.81 of the BF16 kernel's time; the whole mixer saves 5–9 µs, which
  accounts for the step gain. Time a 12-bit kernel on escape-free rows too, rotated over three L2s of the bytes it
  reads: a test row at the escape limit sets a one-row-per-CTA kernel's time, and an under-rotated timing read 265
  GB/s, above the floor (measured: the `-3632696` and `-6bbc4ce` runs). **The up
  linear (636 MB per token) is not worth it in the two forms tried 2026-12-28:** at M = 1,
  PDL-chained, the mixer is 3.4–4.9 µs slower with `spread` and 8.3–9.0 µs slower with `grouped` (paired medians of three
  runs; see "Tried").
  The rest of this item is from before those runs.
  The bytes are a larger lever than the excess over the floor. That excess is 1.08 ms on main
  without overlap (measured); under PDL no HC-only excess is measured, and the 0.29 ms charge is an attribution
  (see "The limit"). 4-bit weights with scales (4.5 bits per
  value) would read about 361 MB instead of 1,283 MB, lowering the HC floor by about 3.5 ms per step at 262.6 GB/s.
  MXFP8 (8.25 bits, **SHA-976**, `Soon`) would read about 662 MB, about 2.4 ms lower (unverified arithmetic: assumes the quantized GEMVs
  reach the same bandwidth, and ignores the overlap with neighbouring kernels). Decision experiment (for **SHA-976**): quantize the HC weights offline, compare logits against BF16 on the fleet prompts, and accept
  only if top-1 agreement and p99 difference stay inside the BF16 run-to-run range (the lab's test, lab:REPORT.md
  §13.13); only then plan the decode and prefill kernels.
- **Why does the 12-bit up kernel lose, and could another form win?** Not known (SHA-1426). With the weights in L2,
  `grouped` takes 26.9 µs, more than the BF16 kernel's 25.2 µs from DRAM, so it would lose even without DRAM reads; that time
  includes L2 reads, so how much of it is decoding is not known. `spread` takes 17.8
  µs warm and its DRAM floor is 19.0 µs (5.00 MB at 262.6 GB/s, arithmetic), yet it takes 28.0–28.5 µs from DRAM, about
  178 GB/s (measured: probes:SHA-1426-hc-up-bf12/README.md; the warm rows are noisy). Two unverified candidates: fewer
  bytes in flight per CTA (15.4 KB loaded before the wait against 20.5 KB), or loading and decoding that do not overlap.
  Decision experiment: time `spread` cold with the decode removed (the packed bytes only folded together). Near 19 µs says
  overlap; near 28 µs says the load pattern, and then a form with more bytes in flight is worth one more probe. It
  runs beside the vLLM lane. At M = 5 `spread` takes 37.8 µs even warm, against 31.4 µs for BF16 from DRAM, so the width kernels
  would still need BF16 weights or a cheaper decode.
- **Does the split down width kernel shorten a verify step? Superseded in part (shipped in SHA-1336, further improved in SHA-1432).** Computing each token's combine and norm once, outside the
  row CTAs, is built and saves 21 µs a mixer in isolation at M = 5 with plain launches (SHA-1336; see "Tried"). Over
  97 mixers that is 2.0 ms at M = 5 and 3.9 ms at M = 8 (unverified arithmetic: isolated plain launches × launches per
  step). Both `--mtp` (SHA-775) and `--drafter` (SHA-884, SHA-1545) run these split kernels in production, and SHA-1432 (PR #235)
  subsequently improved the M = 2..8 kernels further (`gemv_hc_down_inject` 30.6 → 28.7 µs at M = 5 and 36.2 → 32.4 at M = 8, `gemv_hc_up` 31.5 → 30.4 and 35.5 → 31.8; measured: probes:runs/2026-12-29-SHA-1432-r{1,2,5}-{main,wide}). Which part of the pre-split repeated work cost the time (L2 reads vs arithmetic) and the isolated share of the SHA-1336 split alone inside a full verify step remain unmeasured, but no longer block adoption.
- **Answered / current state (2027-01-02): what does speculative decoding (MTP and DFlash2) add?**
  - **MTP (`generate --mtp K`, SHA-775, SHA-1433):** each draft runs the MTP layer's 3 HC mixers at M = 1, the verify pass runs all 97 target mixers at M = K + 1 (e.g. M = 5 for 4 drafts), and prompt prefill runs the MTP layer's prompt blocks with the exact prefill mixer kernels (`--hc-exact` semantics; code: `src/engine/mtp_blocks.rs`).
  - **DFlash2 (`generate --drafter --drafts auto`, SHA-884, SHA-1545):** the drafter itself has no HC mixers, and each verify pass runs the target's 97 mixers at M = 3, 5, 7, or 8 (for 2, 4, 6, or 7 drafts) using the M = 2..8 width kernels (SHA-979 BF16, SHA-1322 12-bit down, SHA-1336 split pre-pass, SHA-1432 multi-token/stream reductions). At prefill, layers tapped by DFlash2 keep streams in rows and store at both mixers (code: `ChunkPlan::keep_rows` in `src/engine/prefill.rs`; SHA-1597, SHA-1621).

## Measuring on GB10

1. `cargo run --release --features cuda -- verify configs/qwen3.8-flash-next-nvfp4.json --bench` on spark-5 times each
   HC kernel over rotated weight copies (max(8, 3 × L2)), the mixer against its 61.9 µs bar, and checks the down
   kernel with and without a pending combine plus a bitwise replay over a NaN sentinel. Each kernel the decode graph
   captures behind a programmatic edge (`Generated::pdl`) gets a second row, `<kernel> pdl`, timed PDL-chained in
   one graph; SHA-941's 236 GB/s criterion is read from those rows.
2. Read the Llama `gemv_lm_head` in the same session; the mixer's bar assumes 245 GB/s.
3. Confirm in the graph with `byte_budget.py` and `window_rank.py`, as in [gemv-m1.md](gemv-m1.md#measuring-a-gemv-on-gb10).
   Rank windows: HC down shares a window with whichever kernel precedes it, and a faster HC down can leave the window
   unchanged. For the HC over-floor figure in all three views (start to end, charge, windows), run
   probes:SHA-1027-hc-over-floor-main/hc_over_floor.py on a PDL trace and a `--no-pdl` trace of the same build. Those
   figures describe a trace; they do not predict a change's gain under PDL. For that, compare the 4K step time of the
   base and the change in randomized paired runs ([../README.md](../README.md), "Reading the numbers").
   probes:SHA-948-pdl/run-pdl-ab.sh runs its configurations one after another in the order listed, and `REPEAT` adds
   one base run at the end. probes:SHA-1057-randomization-test/paired.py draws a seed and prints its random order
   of the two builds under distinct names (`paired.py order --pairs 6 --base <…> --change <…> --out order.json`,
   each `<…>` being `checkout:build dir:extra args`; use the first draw). Run it with that `CONFIGS` and
   `POINTS=4096 REPEAT=`, or `POINTS="smoke 4096" REPEAT=` to check carryover; then `paired.py judge` reads the saved
   runs and gives the verdict. If the verdict is EXTEND, `paired.py order --extend order.json` prints the four extra
   pairs: run them with the same `PREFIX` and judge again.
   A full-model run stops the spark-5 Flash Next lane (`:8112`); ask the user before every stop.
4. Check greedy tokens against the same build, not across builds, when the change reorders a reduction.
5. For stalls and bytes, Nsight Compute on `verify`'s launch, as root, cold L2 (exact command in
   probes:SHA-941-hc-down/README.md, ncu section).
6. For prefill mixers, `cargo run --release --features cuda -- verify configs/qwen3.8-flash-next-nvfp4.json --bench --prefill-tokens 16384`
   times single mixers in tiles and rows, `hc_prefill_combine_down_skip`, `hc_prefill_combine_down_two`, and a layer's two-mixer pair stored
   once vs twice (code: `src/verify/hc_prefill.rs`). Judge end-to-end prefill changes by alternating cold 16K TTFT pairs with the page cache
   dropped and the vLLM lane stopped (`probes:SHA-1621-skip-stream-writes/ttft.sh`), citing only runs with `gpu_shared: no` and `cpu_shared: no`.
