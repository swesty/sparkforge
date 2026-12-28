<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# How `verify --bench` times a row, and which old times are stale

**Times of short rotated rows from before SHA-1341 (2026-12-25) are too low, by up to about 13%.** Such a row reads a
different copy of its weights each launch so that it measures DRAM. Setup writes those copies just before the timing,
and some were still in L2 when the timed launches ran. The kernels did not change; only the reported times do.

Everything measured here is from spark-5 (GB10, driver 580.178.04, CUDA 13.0.88), sparkforge `963ea31` plus
patches, with the vLLM lane resident and idle. Runs disturbed by other GPU work were discarded (measured:
probes:SHA-1341-bench-warmup/README.md, which has the method, the rules fixed before each stage, and the stages that
failed).

## The timer now

- **A row that rotates copies** reads 72 MiB (3 × L2) of a scratch buffer, waits for that read, runs 3 untimed
  warm-ups on copies 0 to 2, then times launches from copy 3 on (code: `time_us_rotated`
  in `src/verify.rs`). `gemv_lm_head` is so large that one copy is its whole rotation; it is timed the same way.
- **A row with no rotation rule** (small fixed inputs, attention, dense prefill) runs 3 warm-ups and is timed, as
  before (code: `time_us`). An eviction queued right ahead of `rmsnorm` made it read 11–15% slower (measured, stage 2).
- **An MXFP8 prefill row** (`quant_mx8_rows` and its GEMMs) is the median of 41 launches, each alone after an eviction, and
  prints their 10th and 90th percentiles; before SHA-1353 it was the median of 7 (code: `time_us_cold`).
- **A PDL-chained row** replays its whole graph untimed, then times a second replay, as before (code: `time_us_pdl`).
- **`qsa_index_select`** has its own eviction, changed in SHA-1319 ([qsa-attention.md](playbooks/qsa-attention.md)).

## What was wrong

| error | rows it moves | size | status |
|---|---|---|---|
| Copies that setup wrote are still in L2 | short rotated rows | the old timer read low by 10.7% on `gemv_shared_gate_up`, 8.8% on `gemv_shared_down`, 9.5% and 8.5% on `gemv_router` (Qwen3-30B-A3B, Inkling), 10.1% on Qwen3-30B-A3B's `gemv_expert_down`, 2.6% on `gemv_ple_value_proj` (measured, stage 5) | fixed |
| Three expert sets, which make 3 × L2, still leave weights in L2 | Flash Next's `moe layer` and `moe layer pdl` | read low by 12% and 15%: 145.0–148.0 µs over 3 sets against 167.0–167.3 over 16, and 136.3–142.6 against 162.1–165.6 a layer (measured, three runs before and two after on one day: probes:runs/2026-12-28-SHA-804-*; the cause: probes:SHA-804-moe-decode/README.md) | fixed in SHA-804: at least 16 sets when the model has the experts |
| The first timed launches read the copies the warm-ups just read | `gdn_recurrence` | reads low by 7–8% (measured, stages 1 and 3). No real effect on other rows | fixed |
| Launches are slower at the start of a row that follows an idle gap, cause unknown. On the one row checked it is not a lower SM clock: after 0.7 s idle the Llama `gemv_lm_head` reads 1.8% slow while the SMs count a clock 0.3% higher (measured: probes:SHA-1321-run-clock/README.md, 4 series each way) | rows of about 1 ms and longer, and the router top-k and route-table rows | reads high: 1.6–2.3% on `gemv_lm_head`, up to 4.6% on grouped prefill stages, 10–20% on the route table (measured, stages 1 and 5) | open |
| Prefill GEMMs run slower for a few ms in every 20 ms | MXFP8 GEMMs. Not two decode rows: `gemv_qsa_in_proj` and `gemv_lm_head` | launches that meet the window read 15–19% high on average, and up to twice the usual time; 0 to 7% of a GEMM's time over all launches (measured, next section) | the row prints its spread; the source is open and nothing tested removes it at full clock |
| A single series sometimes reads high | any short row, now and then | up to 20% on one run's mean (measured, stage 5). Possible example: `gemv_hc_down_inject_m7` read 77.0 and 80.8 µs in two of four runs of one binary and 68.5 and 68.7 µs in the other two, while its twin `gemv_hc_down_final_m7` held 68.4–69.4 µs (measured, probes:SHA-1322-hc-down-width/README.md, 2026-12-27); those runs do not show whether the bench or the kernel's own run time varied. Cause unknown | open |

A larger rotation or one untimed rotation did not fix the first error (measured, stages 3 and 4).

## The 20 ms slow window (SHA-1353, SHA-1358)

**Outcome: the source is not identified. It acts on the GPU's side, on copies into shared memory, and nothing tested turns it
off without costing more than it saves.** The two decode kernels measured, `gemv_qsa_in_proj` and `gemv_lm_head`, lose no more than
noise; other decode kernels were not measured.

Measured on spark-5, 2026-12-27, driver 580.178.04 (probes:SHA-1353-prefill-bench-noise):

- **The slow launches repeat every 20.0 ms.** Folding the launch times at 20.001 to 20.008 ms puts them in about three
  tenths of the period, in three separate runs (`fold-1.txt`, `fold-2.txt`).
- **Every SM slows together.** In a slow launch the slowest tenth of the blocks take about twice as long, on all 48 SMs
  alike; no SM straggles (`blocks-1-summary.txt`).
- **It is not the resident vLLM lane.** The block trace shows the same period and ran with the lane stopped.
- **It is not the SM clock, the L2 eviction, or an idle gap.** The clock read just after each launch is flat across the
  period, and launches are slow about as often queued behind the eviction, behind another launch with no eviction, or after
  a 1 ms or 10 ms gap (`launches-new-1.txt`). The clock the SMs count across a whole launch is flat too: on zeros, launches in the
  window take 10–16% longer at a clock within 0.3% (measured: probes:SHA-1405-cpu-load/README.md). So it is not the clock drop that
  CPU work causes ([gb10.md](gb10.md)). A 10 ms gap adds its own cost, up to about 13% on the shortest kernel.

What it costs and where it acts (measured on spark-5, 2026-12-27, same driver, probes:SHA-1358-20ms-slowdown):

| kernel | time lost at 4,096 rows | at 16,384 rows |
|---|---|---|
| `gemm_gdn_in_proj` | 4.5–5.3% | at least 1.3–2.0% |
| `gemm_gdn_out_proj` | 5.9–7.0% | 3.6–5.0% |
| `gemm_qsa_in_proj` | 5.1–5.9% | at least 1.9–2.5% |
| `gemm_qsa_o_proj` | 6.4–7.4% | 4.6–5.1% |
| `gemm_shared_gate_up` | 2.9–3.6% | 5.9–6.8% |
| `gemm_shared_down` | 0.1–1.1% (noise) | 3.4–4.5% |
| `gemv_qsa_in_proj`, `gemv_lm_head` (decode, one row) | −0.2 to +0.6% (noise) | |

Time lost is the mean launch over the whole period against launches in its fastest three tenths, in three undisturbed runs
on random operands. The same sum at other periods reaches 0.4 to 1.7% (`out/loss-summary.txt`). The two "at least" rows run for
7 to 8 ms, so even their fastest launches may touch the window.

- **CPU reads do not slow.** With the GPU idle, CPU-only DRAM reads show no 20 ms period; a 1% slowdown would have shown. Beside
  the GEMMs, CPU reads get faster while the GEMMs are slow. So DRAM does not stall for everyone (`out/cpu-summary.txt`,
  `out/both-summary.txt`).
- **It hits the copies from L2 and DRAM into shared memory.** `gemm_gdn_out_proj` with its copies removed nearly loses the pattern
  (swing 1.2% against 10.5%); with its multiplies removed it keeps about half (`out/ablate-summary.txt`). In the window L2
  latency rises 12% and DRAM latency 9% (`out/monitor-summary.txt`).
- **It depends on the data.** The same kernel and traffic swings about 9% on random operands and 4% on zeros, at 51 W and 40 W
  (`out/power-summary.txt`).
- **No clock we can read drops**: the GPC, SYS and SM clocks hold, and the driver's power-capping counter does not move
  (`out/counters-summary.txt`). An L2 or interconnect clock is not among the readable metrics.
- **Kernels that run without a break barely show it**: nothing above noise in tensor cores, FMA or DRAM reads, and 1–2% at most in
  L2 reads.

Suspects tested by changing one thing and putting it back (`gemm_gdn_out_proj`, random operands, `out/pause-summary.txt`):

| condition | swing at 20 ms | usual launch |
|---|---|---|
| as is, four runs between the others | 9.5–10.4% | 777–784 µs |
| `dcgm-exporter` paused | 10.8% | 780 µs |
| `gdm` (desktop login) stopped | 10.9% | 777 µs |
| GPU clock locked at 1,500 MHz | 3.2% (0.6% on zeros, noise) | 1,135 µs |

So it is not `dcgm-exporter` or the desktop, which also drives no display. It is not a Linux interrupt either: no interrupt line has
a 50-a-second part in step with it (`out/irq-gemm-2.txt`). Locking the clock is no fix: the launch takes 46% longer.

**The lock does not help by spacing the copies out.** A locked clock also makes the copies less frequent, so waits were added to each
step of `gemm_gdn_out_proj` at full clock until its usual launch took the locked launch's 1,135 µs. The output bytes stay the same
(measured, two undisturbed runs, conditions in random order, `out/waits-summary.txt`):

| condition, full clock except the last row | usual launch | swing, random operands | power | swing, zeros |
|---|---|---|---|---|
| as is | 803 µs | 8.6–10.2% | 65–66 W | 3.9–4.4% |
| waits, threads spinning | 1,135–1,146 µs | 9.2–9.4% | 68–70 W | 4.4–4.7% |
| waits filled with the kernel's own multiplies | 1,137–1,141 µs | 9.0–9.8% | 69–70 W | 4.5–4.6% |
| waits, threads asleep | 1,137–1,139 µs | 8.7–9.1% | 66–67 W | 3.1–3.5% |
| waits with no copy in flight, so a late copy cannot hide behind one | 1,135–1,138 µs | 11.2–11.3% | 66–68 W | 3.5–4.1% |
| clock locked at 1,500 MHz (the earlier test) | 1,135 µs | 3.2% | 26 W | 0.6% (noise) |

So what shrinks the swing is the lower clock itself, or the lower voltage and power that come with it (inference: they are what still
differs between the last row and the others). The likeliest source is the GPU's own power or clock control (unverified). Two limits:

- The waits did not lower the power, so this test does not separate clock from power.
- They slow the average pace of the copies, not each copy, which still moves at full-clock speed.

Decision experiment for clock against power (not run; the lock needs root on spark-5): lock the clock at several steps between 1,500 and
2,400 MHz, and at each run random operands and zeros, with power recorded. Compare runs of about equal power at different clocks. If they
swing alike, power is what matters; if the swing follows the clock at equal power, the clock or its voltage is.

To compare two builds, interleave their launches and vary the gaps so neither locks to the period, as
probes:SHA-1353-prefill-bench-noise/compare.cu does.

## Each rotated row: old error and new time

"Old reading against a clean L2" is the old bench's own number against the same launches timed after an L2 eviction in
the same run: mean and range over 3 to 6 runs (stages 1 and 2). A range that reaches far above zero holds a run whose
single series read high. The clean-L2 times for `gdn_recurrence` still reuse the warm-ups' states, so its full error is
the 7–8% above. "New time" is the new timer's mean and range over 3 runs (stage 5), 16 to 48 series a run. Use it in
place of an older isolated time; when comparing two builds, still time both in one session.

**Flash Next (`configs/qwen3.8-flash-next-nvfp4.json`)**

| row | old reading against a clean L2 | new time, µs |
|---|---|---|
| `gemv_hc_down_inject`, 12-bit rows | −6.5% (−8.2 to −4.1) | 33.2 (32.9–33.7) |
| `gemv_hc_down_inject`, 12-bit, no escapes | −5.6% (−8.0 to −4.5) | 24.2 (24.0–24.6) |
| `gemv_hc_down_inject`, BF16 | +0.8% (−0.6 to +1.7) | 31.2 (31.0–31.4) |
| `gemv_hc_down_final`, 12-bit rows | +1.2% (−0.3 to +2.4) | 26.6 (26.5–26.6) |
| `gemv_hc_down_final`, 12-bit, no escapes | −6.0% (−9.4 to −3.9) | 24.2 (24.1–24.3) |
| `gemv_hc_down_final`, BF16 | +5.7% (−2.8 to +39.2) | 30.6 (30.3–30.9) |
| `gemv_hc_up` | −5.2% (−7.9 to −0.4) | 29.5 (29.4–29.5) |
| `gemv_gdn_in_proj` | −1.8% (−3.0 to −0.5) | 166.9 (166.5–167.2) |
| `gemv_gdn_out_proj` | −2.8% (−3.5 to −1.8) | 69.4 (69.2–69.5) |
| `gemv_qsa_in_proj` | −1.3% (−2.7 to −0.5) | 143.4 (142.6–144.6) |
| `gemv_qsa_o_proj` | −3.4% (−4.1 to −2.6) | 69.4 (68.8–69.8) |
| `gemv_expert_gate_up` | +1.0% (−1.6 to +7.2) | 80.7 (80.4–81.0) |
| `gemv_expert_down` | −1.2% (−2.0 to −0.0) | 43.7 (43.6–43.9) |
| `gemv_shared_gate_up` | −5.9% (−15.1 to +27.0) | 17.3 (17.2–17.4) |
| `gemv_shared_down` | −11.9% (−13.8 to −9.1) | 10.2 (10.2–10.3) |
| `gemv_ple_key_proj` | −0.7% (−1.7 to +0.4) | 210.7 (209.7–211.7) |
| `gemv_ple_value_proj` | −0.9% (−1.9 to +0.1) | 55.5 (55.2–55.9) |
| `gemv_lm_head`, BF16 | +1.3% (+0.5 to +3.2) | 5,209 (5,199–5,221) |
| `gemv_lm_head`, 12-bit | +1.2% (−1.8 to +3.0) | 3,839 (3,837–3,843) |
| `hc_mixer`, 12-bit down | −3.6% (−5.2 to −2.1) | 55.1 (55.0–55.2) |
| `hc_mixer`, BF16 | −1.8% (−4.2 to +3.9) | 58.3 (57.5–59.1) |
| `gemv_gdn_in_proj_m5` | −3.3% (−4.6 to −1.5) | 174.7 (174.2–175.4) |
| `gemv_gdn_out_proj_m5` | −1.5% (−2.4 to −0.1) | 75.4 (75.0–76.0) |
| `gemv_qsa_in_proj_m5` | −3.3% (−3.8 to −2.7) | 147.9 (147.5–148.2) |
| `gemv_qsa_o_proj_m5` | −2.6% (−3.3 to −1.2) | 76.3 (75.8–77.0) |
| `gemv_shared_gate_up_m5` | −7.3% (−7.8 to −6.8) | 22.6 (22.2–22.9) |
| `gemv_shared_down_m5` | −6.7% (−7.1 to −6.3) | 15.5 (15.4–15.6) |
| `gemv_ple_key_proj_m5` | −1.3% (−2.4 to −0.2) | 212.6 (211.7–214.3) |
| `gemv_ple_value_proj_m5` | −3.6% (−4.0 to −3.2) | 65.9 (65.8–66.1) |
| `gemv_lm_head_m5` | +3.7% (+3.1 to +4.6) | 3,703 (3,694–3,713) |
| `gemv_hc_up_m5` | −4.0% (−5.3 to −2.7) | 32.8 (32.1–33.6) |
| `moe_router_m5` | +1.3% (−3.1 to +8.1) | 45.5 (45.2–45.6) |
| `gdn_recurrence` | −4.0% (−6.3 to −1.0) | 30.8 (30.6–31.0) |
| `moe_router` | −6.5% (−10.8 to +4.5) | 20.4 (20.3–20.4) |
| MoE layer | −2.7% (−5.6 to −1.3) | 146.1 (145.8–146.4); 167.0–167.3 over 16 sets since SHA-804 |

**Llama 3.1 8B (BF16)**

| row | old reading against a clean L2 | new time, µs |
|---|---|---|
| `gemv_qkv_proj` | −2.0% (−2.8 to −1.1) | 205.8 (204.3–208.1) |
| `gemv_o_proj` | −1.0% (−1.6 to −0.6) | 138.2 (137.7–138.6) |
| `gemv_gate_up_proj` | +0.2% (−0.2 to +0.9) | 958.2 (945.6–970.2) |
| `gemv_down_proj` | −0.8% (−0.8 to −0.7) | 495.3 (492.6–498.8) |
| `gemv_lm_head` | +0.7% (+0.3 to +1.6) | 4,403 (4,399–4,406) |

**Qwen3-30B-A3B (BF16)**

| row | old reading against a clean L2 | new time, µs |
|---|---|---|
| `gemv_qkv_proj` | −3.7% (−8.4 to −1.5) | 80.8 (79.6–81.5) |
| `gemv_o_proj` | −1.4% (−4.1 to +0.4) | 70.5 (70.0–70.9) |
| `gemv_router` | −11.1% (−13.0 to −10.0) | 6.1 (6.1–6.1) |
| `gemv_expert_gate_up` | −5.9% (−8.5 to −4.7) | 28.6 (28.5–28.6) |
| `gemv_expert_down` | −10.2% (−11.9 to −8.1) | 15.6 (15.6–15.6) |
| `gemv_lm_head` | +1.5% (+0.3 to +2.6) | 2,601 (2,598–2,603) |
| `moe_router` | −7.6% (−8.3 to −7.3) | 8.2 (8.2–8.3) |
| MoE layer | −0.8% (−1.4 to −0.2) | 327.8 (323.1–331.9) |

**Inkling 2 Mini**

| row | old reading against a clean L2 | new time, µs |
|---|---|---|
| `gemv_qkv_proj` | −5.1% (−7.9 to −2.5) | 30.0 (30.0–30.1) |
| `gemv_o_proj` | −10.4% (−15.3 to −7.9) | 19.9 (19.7–20.1) |
| `gemv_router` | −4.2% (−12.1 to +23.6) | 6.2 (6.1–6.2) |
| `gemv_expert_gate_up` | −1.1% (−4.3 to +3.2) | 100.9 (100.6–101.2) |
| `gemv_expert_down` | −0.8% (−3.2 to +5.9) | 52.0 (51.6–52.6) |
| `gemv_lm_head` | +1.1% (+0.4 to +1.5) | 3,903 (3,896–3,906) |
| `moe_router` | −2.8% (−6.3 to +12.7) | 8.3 (8.2–8.4) |

**Flash Next MoE prefill stages**

The routed rows are the kernels before SHA-1323, which made them faster: its layer reads 6.22, 7.91 and 17.24 ms at
2,048, 4,096 and 16,384 tokens on the same bench (measured: medians of 3 runs, probes:runs/2026-12-26-SHA-1323-merged-r1 to -r3).

Mostly long rows, whose remaining error is the slow start after an idle gap. All routed rows replay recorded routes.
"Layer 47" is the bench of the grouped kernels alone; its 16,384 tokens are 14,568 recorded ones plus 1,816 repeats.
"Layer 0" is from the layer bench, which times all 48 layers; only layer 0 was repeated in the paired trials. Old errors
are from 3 runs of stage 1 (measured: probes:SHA-1341-bench-warmup/table.txt).

| tokens | stage | old reading against a clean L2 | new time, µs |
|---|---|---|---|
| 2,048, layer 47 | activation quantiser | +1.1% (+1.0 to +1.2) | 138 (135–139) |
| 2,048, layer 47 | `gate_up` | −0.4% (−4.7 to +3.1) | 3,753 (3,741–3,764) |
| 2,048, layer 47 | `down` | −0.9% (−2.6 to +1.2) | 2,945 (2,938–2,950) |
| 2,048, layer 47 | routed layer | +1.8% (+0.4 to +2.9) | 6,761 (6,735–6,798) |
| 4,096, layer 47 | activation quantiser | +17.0% (+16.6 to +17.5) | 110 (107–111) |
| 4,096, layer 47 | `gate_up` | +1.3% (+0.5 to +2.3) | 4,694 (4,688–4,704) |
| 4,096, layer 47 | `down` | +1.1% (−2.5 to +2.9) | 4,160 (4,139–4,172) |
| 4,096, layer 47 | routed layer | +1.0% (+0.0 to +2.3) | 8,991 (8,988–8,995) |
| 16,384, layer 47 | activation quantiser | −2.3% (−3.9 to −1.5) | 493 (491–496) |
| 16,384, layer 47 | `gate_up` | +1.2% (+1.0 to +1.2) | 9,139 (9,080–9,173) |
| 16,384, layer 47 | `down` | +2.2% (+1.3 to +3.5) | 11,664 (11,641–11,708) |
| 16,384, layer 47 | routed layer | +0.5% (−0.3 to +1.3) | 21,733 (21,720–21,752) |
| 16,384 | router | +2.5% (−0.3 to +4.3) | 865 (855–878) |
| 16,384 | shared `gate_up` | −0.4% (−2.8 to +0.9) | 1,538 (1,535–1,539) |
| 16,384 | shared `down` | −1.3% (−1.6 to −1.0) | 907 (903–911) |
| 16,384 | shared expert | +0.8% (−0.0 to +1.4) | 3,822 (3,806–3,836) |
| 16,384, layer 0 | activation quantiser | −1.4% (−1.8 to −1.2) | 481 (478–484) |
| 16,384, layer 0 | `gate_up` | +1.0% (+0.8 to +1.2) | 8,680 (8,674–8,686) |
| 16,384, layer 0 | `down` | +2.1% (+1.8 to +2.8) | 11,754 (11,738–11,775) |
| 16,384, layer 0 | routed layer | −0.5% (−1.5 to +0.3) | 21,275 (21,252–21,308) |

## Rows whose timing did not change

| rows | why |
|---|---|
| `rmsnorm`, `rope_kv_append`, `silu_mul`, `residual_add`, `sample_temperature`, `qsa_index_prep` | They read the same small input every launch, so there is no rotation to protect. `rmsnorm` reads 13–21% and Llama's `silu_mul` 10% faster than after an eviction; decode sits closer to one or the other depending on the kernel before it, which this bench does not model |
| `attn_decode`, `attn_prefill`, dense `gemm_*` | Each launch reads far more than L2 holds. Moved by −2.6% to +2.0% |
| `qsa_sparse_attention` | One fixed input, −3.3% (−7.5 to −1.2) |
| the router top-k and MoE route table | No rotation; the idle clock is their error |
| `<kernel> pdl` rows | A whole untimed graph replay comes first. SHA-804 later moved Flash Next's `moe layer pdl`, for a different reason (first table). Moved by −2.4% to +0.7%, apart from one `gemv_hc_down_final` series that read 27% high |
| the MoE layer at M > 1 against M = 1 (`moe_mixed_widths`) | Both sides reread one expert set, so its times are not DRAM times; the row compares them with each other |
| `qsa_index_select` | Its own eviction, measured in SHA-1319 |

## Past decisions checked against this error

- **`gemv_shared_gate_up` is behind FlashInfer, not level with it.** The table in
  [gemv-m1.md](playbooks/gemv-m1.md) had 213 against b12x's 212 GB/s. The new time, 17.3 µs, is about 196 GB/s, so
  b12x is about 8% ahead. The two benches still differ, which SHA-1267 is to settle.
- **`gemv_shared_down` is further behind:** 10.2 µs is about 165 GB/s, not 181, against b12x's 193.
- **PR #33's `hc_mixer` pass against its 61.9 µs bar is not supported.** It read 60.9–61.9 µs, and the old timer read
  the BF16 mixer about 2% low, so its true time was probably above the bar (unverified: that kernel was not re-timed).
  Today's one-row mixer takes 58.3 µs with BF16 weights and passes that bar.
- **The default 12-bit `hc_mixer` misses its own budget, which it seemed to meet.** The budget is 1.15 × weight bytes /
  245 GB/s, so it shrinks with the 12-bit bytes to 54.1 µs. The old timer reported 51.4–53.9 µs; the new one gives
  55.0–55.2 µs over repeated series, about 2% over (measured, stage 5; the runs' `hc_mixer` rows print the budget). The
  kernel stays the default on its measured step gain (SHA-916), and its PDL-chained time, how decode launches it, is
  45.9 µs (measured: probes:runs/2026-12-26-SHA-1341-final-r1-flash).
- **These stand, because both sides used the same timer and the gap was larger than the error, or because the step
  time decided:** the one-row HC down (PR #90), F9 (PR #39), the MXFP8 f64 fallback (PR #31), the 12-bit HC down and
  `lm_head` (SHA-916), the router's threshold top-k (SHA-942) and the SHA-995 prefetch, which used PDL rows. SHA-804 later found those
  `moe layer pdl` rows about 15% low, on both sides of each comparison; SHA-942 and SHA-995 were decided by the step time.
- **`gdn_recurrence` still meets its 35 µs bar** at 30.8 µs. The 1–2% differences between its PR #38 to #55 versions
  are smaller than the error and rank nothing; those changes were made for correctness.
- **The width targets of SHA-979 keep their verdicts, except near the line.** The M = 1 and M = 5 kernels of a row
  err by similar amounts, so most ratios move by under 2 points, inside the run-to-run spread the
  [gemv-m2-5.md](playbooks/gemv-m2-5.md) table already states.
- **Prefill variants within about 3% of each other** (the BM tie at 4,096 tokens in
  [prefill-gemm.md](playbooks/prefill-gemm.md)) stay ties: the clock at the start of a row is not controlled yet. SHA-1314's 17% gain is far
  outside it.

## A plain run of the committed timer

One undisturbed `verify --bench` run per config passes every check (measured: probes:runs/2026-12-26-SHA-1341-final-r1-*,
in `-flash`, `-llama`, `-qwen30` and `-inkling`). Each row is a single series there, so it can miss the ranges above:
`gemv_shared_down` read 10.2 µs, but `gemv_shared_gate_up` 18.6 against 17.2–17.4.

## Open questions

- **Why do the MXFP8 shared rows run 4–5% faster right after a rotation, even one of 12 × L2?** Not address
  translation and not the launch queue (measured, stage 4). Decision experiment: read `lts__d_sectors_fill_sysmem.sum`
  under Nsight Compute for a launch after a rotation and one after an eviction. Equal fills rule out L2 hits.
- **Why does a larger allocation slow some rows?** Qwen3-30B-A3B's `gemv_qkv_proj` went from 80 to 98 µs when its
  copies grew from 72 to 144 MiB (measured, stage 4). Decision experiment: allocate the larger buffer but rotate over
  the smaller part of it. If the row is still slow, the allocation is the cause, not the rotation.
- **Why does `rmsnorm` read faster in the bench than after a plain wait?** 2.7–3.5 against 3.4–3.6 µs (measured,
  stage 2).
