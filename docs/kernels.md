# Kernels: what each one is, how fast it is, and what changed it

Last updated 2026-12-29. Part 1 is a scoreboard with one row per kernel family. Part 2 is the history of
each family, PR by PR. Part 3 is the catalog of what every generated kernel does, and Part 4 the detailed
measurement notes; both were moved here unchanged from the README. For the comparison with vLLM see
[performance.md](performance.md).

Conventions: `PR #n` is a merged pull request in `swesty/sparkforge`; `SHA-n` is a Linear issue in team SHA;
GB/s is bytes read from DRAM per second (the planner's byte count over the measured time); the "bar" is the
number the ticket's review gate used. All numbers are from a GB10 (spark-5, CUDA 13.0) unless a row says
otherwise, and "run-to-run variation" is about 2%.

## Part 1. Scoreboard

### Decode kernels (batch 1, bandwidth-bound)

| kernel family | latest measurement | bar or ceiling | built in | open work |
|---|---|---|---|---|
| BF16 GEMV (Llama `qkv`, `o`, `gate_up`, `down`, `lm_head`) | `lm_head` 235–251 GB/s across days; 12.1 tok/s at 32K end to end (planner 12.2); 12.4 tok/s from summed isolated kernel times | about 90% of the 273 GB/s spec | PR #1, #26 (SHA-755) | SHA-805: pick the `lm_head` and router GEMV from the resolved format |
| Dense decode attention, `attn_decode_split` + `combine` | 603 µs, 223 GB/s at 32K | – | PR #1 | SHA-749 (profile at 8K, 16-byte `cp.async`, in-kernel merge) |
| NVFP4 GEMV, dense and grouped experts | Flash Next gate/up 220–224 GB/s (10 experts); Qwen3-30B-A3B gate/up 240 GB/s | 225 GB/s | PR #20 (SHA-756) | PDL (SHA-948) overlaps the 2.1 µs launch gap |
| MXFP8 GEMV with fused input projections | `gdn_in_proj` 244–250 GB/s; `qsa_in_proj` 246–249; `gdn_out_proj` 235 | 225 GB/s above 10 MB | PR #31 (SHA-768) | SHA-943: whole waves for `gdn_out_proj` and `qsa_o_proj` (76–77% of peak in the graph). `gdn_in_proj` is 1.12 ms per step over the 273 GB/s floor (84% of peak) and has no ticket yet |
| HyperConnection mixer (down, up) | `hc_mixer` 57.5–59.1 µs with BF16 weights, 55.0–55.2 µs with 12-bit down weights (one-row down, SHA-1341's bench) | 61.9 µs BF16, 54.1 µs 12-bit (1.15 × bytes / 245 GB/s); the 12-bit one misses by about 2% | PR #33 (SHA-769) | SHA-941: 1.4 ms per step over the 273 GB/s floor at `b5efc54`; main `cd51327` 1.27 ms without PDL, and no HC-only figure with PDL (see `knowledge/playbooks/hyperconnection.md`, "The limit") |
| Gated DeltaNet recurrence (+ conv1d epilogue) | 30.6–31.0 µs, 204 GB/s (27.6–28.4 before SHA-1341's bench change) | 35 µs | PR #38, #43, #49, #55 (SHA-770) | none: its 303 GB/s in the trace is L2-resident state |
| QSA indexer (`qsa_index_prep`, `qsa_index_select`) | select 152 µs at 262K context (keys from DRAM); 12.7 µs at 2,051 | – | PR #32 and follow-ups (SHA-771) | none open |
| QSA sparse attention | 16.4 µs per launch (verify, merged head; 14.4 before the review fixes, one run each, cause of the difference unresolved); 32.6 µs added per launch in the graph at 4K, 0.39 ms per step; the MTP verify pass's 5 rows in one launch, 43.1 µs per layer against 178.1 µs for 5 launches | at most 1 ms per step | SHA-1315 (tensor cores), after PR #82 (SHA-915) | open: why the graph time is above the step-like probe's 23.9 µs (`knowledge/playbooks/qsa-attention.md`, Open questions) |
| DFlash2 drafter (`dflash_*`; runs in `generate --drafter`) | with the 4-bit draft head, whole pass 5.94 ms at 5 block rows (236 GB/s), 5.83 at 2 and 6.34 at 8 | 5.3 ms at 262.6 GB/s | SHA-884 | the draft count is chosen every round since SHA-1545; what direct reads cost an overlapped pass is open (`knowledge/playbooks/dflash2-drafter.md`) |
| MoE router + top-k | 20.3–20.4 µs, 129 GB/s (Flash Next, after SHA-942's top-k and SHA-1341's bench change; 16.3 before both) | – | PR #34 (SHA-758) | SHA-942: 64 CTAs at 23% occupancy |
| MoE layer (router, grouped gate/up with SiLU, grouped down with combine) | Flash Next 167.0–167.3 µs, 3 launches, and 162.1–165.6 µs a layer PDL-chained (145.0–148.0 and 136.3–142.6 before SHA-804's bench change); Qwen3-30B-A3B 323–332 µs | loads alone 147–151 µs | PR #34, #39 (SHA-842) | none planned: SHA-804 found no faster version of the two kernels; one merged persistent kernel is untried and worth at most 0.4–0.6 ms a step (inference) |
| Sampler (greedy and Gumbel-max temperature), `argmax_advance` | 22.6 µs for the pair, vocabulary 248,320 | – | SHA-774 (branch) | SHA-962 |
| MTP draft layer (input fusion, `fc` GEMVs, QSA projections, HyperConnection mixers, F9 MoE), one row | `gemv_mtp_qsa_in_proj` 289.8 µs, 246 GB/s; `gemv_mtp_fc_embedding` 57.0 µs, 230; `mtp_moe_mixed_gate_up` 162.2 µs, 231; `gemv_mtp_hc_up` 29.9 µs | 225 GB/s | SHA-775 (`7851da7`, run `mtp-kernels-bench-3`) | the drafts' `lm_head` reads, 16.3 ms of a round, take 6.4 on the 4-bit copy (SHA-1484) |
| Verify widths at M = 5 (the MTP verify pass) | `gemv_lm_head_m5` 4,032.0 µs, 237 GB/s; `gemv_gdn_in_proj_m5` 186.4 µs, 233; `moe_mixed_gate_up_m5` with down 401.7 µs, 240 (448.0 before SHA-1432 in the same session); `mtp_moe_mixed_gate_up_m8` with down 698.1 µs, 224 (751.9 before) | 225 GB/s | PRs #160, #205 (SHA-979, SHA-1336), SHA-1432; run by SHA-775 | none |
| Speculation control: `argmax_rows`, `sample_rows_partials`, `accept_greedy`, `accept_sampled`, `state_select`, `qsa_draft_selection` | 20.6, 332.6, 4.1, 17.7, 16.4 (2.4 MB; 1,066.2 while it copied GDN states) and 4.1 µs | `state_select` under 2% of a round (D3): 0.1% measured | SHA-775 (`7851da7`); `state_select` SHA-1493 (`e8149f9`) | none |
| PDL on the decode graph | −0.56 ms per token at 4K | est. 0.24–0.76 ms | branch for SHA-948, not merged | two follow-up tests in the SHA-948 comment |

### Prefill kernels

| kernel | latest measurement | reference | built in | open work |
|---|---|---|---|---|
| BF16 GEMM (`mma.sync m16n8k16`, `cp.async`, `ldmatrix`) | 65.6–75.1 TFLOP/s at M = 2048 | cuBLAS 81.3–100.8 | PR #27 (SHA-751) | SHA-830: any K % 8 == 0 |
| `attn_prefill` (FlashAttention-2 style) | 68.4–68.9 TFLOP/s at 2,048 tokens, 79.6–80.3 at 8,192 | a 192 × 64 tile reaches 85.3 at 8,192 | PR #28 (SHA-828) | none open |
| Grouped NVFP4 W4A4 routed experts (`quant_fp4_rows`, `gemm_moe_gate_up_fp4`, `gemm_moe_down_fp4`), Flash Next | 16.81 ms a layer for 16,384 tokens (`gate_up` 133 TFLOP/s, 27% of peak; `down` 66, 13%), from 17.46 in the same session; SHA-1588's `gate_up` 7.80 and 7.86 ms (137–138 TFLOP/s) against 8.06 and 8.09 on `main` (`d6eb91f`), lane stopped, with the layer level at 16.7–16.9 ms on both, and 20 ms off a cold 16K prompt | vLLM b12x 36.8 ms for 14,568 tokens; weight floor 4.59 ms | SHA-759, SHA-1323 (two blocks per SM), SHA-1455 (`down` keeps its activations), SHA-1588 (`gate_up` two pairs a block at BM 128) | the gap to the floor, 3.7× here (every layer takes 16.8–17.8 ms at 16K): `gate_up`'s loads (`knowledge/playbooks/prefill-gemm.md`, "Open questions") |
| MoE layer at prefill (router GEMM, top-k, device route table, MXFP8 shared expert, grouped routed experts), Flash Next | 945 ms per 16K prefill over 48 layers' real routes: routed 800, shared 91 with the quantizer that now serves both, router and top-k 48, route table 5 (SHA-1457, median of 3; its base read 960 in the same session) | vLLM b12x routed only: 1,766 ms real text (14,568 tokens), 1,366 ms random tokens (16K) | SHA-777; routed experts SHA-1323, SHA-1455; shared expert SHA-1349, folded into three kernels in SHA-1429, one quantizer for both kinds of expert in SHA-1457 | the routed experts, 85% of the layer (`knowledge/playbooks/prefill-gemm.md`, "Open questions") |
| MXFP8 GEMM (`mma.sync m16n8k32` with hardware block scales, TMA loads) and `quant_mx8_rows`, Flash Next's six dense MXFP8 linears | at 16,384 tokens 163–179 TFLOP/s (65–72% of the 249 peak), `shared_down` 112 (45%, DRAM caps it at 59%); at 4,096 153–172 (61–69%) and 116 (47%) | FlashInfer 0.7.7 at 4,096: b12x 158 on the GDN input projection, cuDNN 127–176 on the rest | SHA-776 | `generate` on the chunk runner (SHA-1361), which calls it for GDN, QSA and the shared expert; cuDNN is 4–13% faster on three shapes at 4,096 |
| HyperConnection mixer at prefill (combine and norm factor, down, up), Flash Next | 16,384 tokens: 6.5–6.7 ms a mixer that stores its streams, 12.4 ms a layer's two, 0.60 s over 96 | memory floor 4.52 ms a mixer, 0.43 s; vLLM 0.73–1.0 s | SHA-1360, SHA-1380, SHA-1430, SHA-1597, SHA-1621 | One pass over the streams, the default since it passed a full accuracy benchmark (SHA-1430), with the streams in tiles (SHA-1597; 6.9–7.0 ms in rows) and stored once per layer (SHA-1621). The exact kernels (`--hc-exact`) take 8.4–8.9 ms |
| QSA at prefill (K/V and index prep, top-512 selection, gated attention), Flash Next | 16,384 tokens: 15.6 ms a layer, 0.187 s over 12 (prep 0.496, selection 2.15, attention 13.1) | attention's matrix work 5.5 ms a layer; vLLM's attention alone about 62 ms, 29.4 with the lab's fixes | SHA-757 | dependent instructions in the attention (`knowledge/playbooks/qsa-attention.md`, "Open questions") |
| MTP layer's caches after a prompt (`gemm_mtp_fc`, `gemm_mtp_qsa_in_proj`, the exact mixer, `qsa_prefill_prep`), Flash Next | 53.7–54.1 ms for 16,383 positions, 13.5–14.3 for 4,095; `gemm_mtp_fc` 68 TFLOP/s, `gemm_mtp_qsa_in_proj` 62 | 4,522.7 and 1,120.0 ms with the whole layer, 8 positions at a time | SHA-1433 | none open |
| GDN at prefill (`gdn_prefill`: convolution, norms, gates, recurrence and gated norm), Flash Next | 16,384 tokens: 3.49–3.58 ms a layer, 126–129 ms over 36 | memory floor 2.85 ms a layer, 103 ms; vLLM's GDN core 308 ms over 36 | SHA-778 | a Flash Next `prefill_chunk` to call it |

### Loader, reference and harness

| piece | latest measurement | built in |
|---|---|---|
| Weight loader (safetensors, positioned reads, validated, one admission lock) | Llama 3.1 8B 13.98 GiB in 6.3 s warm; Flash Next 76.60 GB in 16.62 s (disk-mode PLE) | PR #4, #13–#16, #19 (SHA-745, 765, 791) |
| Disk-mode PLE reads with io_uring | gather fits a decode step | PR #59 (SHA-792) |
| CPU f64 reference for one decode step, per-layer GPU diff | tested in CI; the GPU matches it layer by layer | PR #25 (SHA-746) |
| `verify`: every generated kernel needs a covering check | 22 rows on Flash Next at `835712a`, all pass; fails if a kernel gets no check | PR #62, #67, #71, #77, #79 (SHA-857, 919, 928, 949, 960) |

## Part 2. Progression, kernel by kernel

Rows quote merged PR bodies. The raw PR lines are in `sparkforge-probes/runs/pr-bench-lines.md`, and the
raw-run baseline is `runs/2026-12-01-SHA-baseline-main-835712a-*`.

### Weight loader

| PR | what changed | result |
|---|---|---|
| #4 | Copy from the mapping, which the loader first tried zero-copy through ATS | 40.5–41.8 s for 13.98 GiB (0.35 GB/s); `MADV_SEQUENTIAL` made it worse (47.9 s) |
| #4 | Positioned reads | 10.3–10.8 s; 6.3 s with a warm page cache |
| #4 | Why not zero-copy | first touch about 0.3 GB/s and about 35% below device memory even warm, so the ticket's "no host-to-device copies" outcome was dropped |
| #15 | `sha2` with its `asm` feature | 2.14 GB/s hashing on GB10, against 0.57 GB/s without |
| #19 | Flash Next checkpoint into GPU memory | 76.60 GB in 16.62 s (disk-mode PLE); 105.40 GB in 46.33 s (resident) |

### NVFP4 routed-expert GEMV, Flash Next gate/up, 10 experts per launch (bar 225 GB/s)

| PR | GB/s | what changed |
|---|---|---|
| #20 | 211–212 | first version (codex-review cycle 1: under 225) |
| #20 | 221–222 | all loads of a 4-tile group issued before the math; scales as one word per lane plus shuffles |
| #20 | 221–223 (83.0 µs) | nsys: kernel 81.3 µs (227 GB/s) with a 2.1 µs gap between launches; accepted as a known miss, deferred to PDL |
| #20 | 198 | regression found later: 4 distinct global scales per lane took 68 registers, 3 blocks per SM, two waves on 48 SMs |
| #20 | 220–221 | fixed with one scale per tile: 55 registers |

With 20 or 40 experts per launch the same kernel reads 228–234 GB/s, so the shortfall at 10 is per-launch fill and drain.

### MXFP8 GEMVs (bar 225 GB/s for 10 MB and up), all in PR #31

`gemv_gdn_in_proj` (16,480 × 2560): 247 GB/s (first version) → 262–263 (invalid: timed with all-zero scale bytes, which hit
only the rare tiny-scale path) → 246–248 with real scales → 244 (final). `gemv_shared_down`, the smallest: 187 → 150
(carrying every chunk in f64 cost the small GEMVs about 20%) → 170–171 (f32 with an f64 fallback) → 183–185 (cold paths merged).

### HyperConnection mixer (budget 61.9 µs)

| PR | `hc_mixer` | note |
|---|---|---|
| #33 | 60.9–61.9 µs | first version; down 31.2–31.4 µs, up 28.6 µs |
| #33 | 61.5–61.6 µs | after rebases onto the MoE and indexer kernels |
| SHA-1341 | 57.5–59.1 µs (BF16), 55.0–55.2 µs (12-bit down) | today's one-row kernels, **bench changed**: L2 evicted before the warm-ups; the BF16 times above read about 2% low, so #33 was probably above the budget |

That day the Llama `lm_head` read 236–239 GB/s instead of 242–251, so the equivalent budget was about 64 µs.
Since then (SHA-941, in progress): in isolation a one-row-per-CTA GEMV reaches 247 GB/s against the real kernel's 211, but the
fused combine and norm cost 3.2 µs of the real kernel's 31.4 µs; a separate pre-pass plus a PDL-launched GEMV measured 28.15 µs.
Built in sparkforge on 2026-12-07 against today's one-row kernel (PR #90), both under PDL, the pre-pass was 0.4–0.5 µs faster per
down launch in isolation, and 10 randomized 4K step pairs detected no gain (median paired difference at least
−0.229 and at most +0.192 ms, one-sided 98.9% sign-test bounds), so it was not adopted (`knowledge/playbooks/hyperconnection.md`, "Tried, and what happened").

### MoE layer, Flash Next

| PR | layer time | launches | note |
|---|---|---|---|
| #34 | 161.7 µs (217 GB/s) | 7 | composed layer |
| #39 | 142.1–148.3 µs (249 GB/s) | 3 | F9 fused gate/up and down; the 7-launch layer in the same session was 160.9–162.1 µs |
| #45 | 146.2–152.9 µs | 3 | **bench changed**: rotated 35.3 MB weight sets read from DRAM |
| #51, #54 | 144.6–147.2 µs | 3 | follow-ups |
| SHA-1341 | 145.8–146.4 µs | 3 | **bench changed**: L2 evicted before the warm-ups; earlier times read about 3% low; kernel unchanged |
| SHA-804 | 167.0–167.3 µs (145.0–148.0 with the old bench the same day) | 3 | **bench changed**: 16 expert sets, not 3, which partly stayed in L2; times from #45 on read about 12% low against it; kernel unchanged |

With 16 sets the PDL-chained row reads 162.1–165.6 µs a layer, against 136.3–142.6 over 3 sets (probes `runs/2026-12-28-SHA-804-*`,
spark-5, two runs after and three before). Loads alone over the layer's bytes take 147–151 µs in the best orders tried, so the
floor below is too low: its 258 GB/s is one contiguous pass, which ten scattered experts do not reach (probes
`SHA-804-moe-decode/README.md`).

Streaming floor (PR #39): the layer reads 35.3 MB in total, of which the router's weights are about 2.6 MB (512 × 2,560 BF16) and
the routed and shared experts about 32.7 MB (gate/up 21.8 MB plus down 10.9 MB per layer). The experts alone at 258 GB/s take about
126.7 µs (32.7 MB / 258 GB/s), and the router measures about 16 µs, so the floor is about 143 µs. Dividing the 35.3 MB total by 258 GB/s
would give 136.8 µs and wrongly count the router's bytes twice. Qwen3-30B-A3B's decode estimate at 32K went from
42.99 ms (23.3 tok/s, a launch per expert) to 40.64 ms (24.6 tok/s) with the fused layer (PR #34).

### Gated DeltaNet recurrence (bar 35 µs)

| PR | time | note |
|---|---|---|
| #38 | 29.4–30.9 µs | standalone prototype with 8, 16 and 32 warps per CTA |
| #38 | 28.0–28.4 µs | first kernel |
| #38 | 27.4–27.5 µs | decay before the reduction, as the reference does |
| #43 | 27.8 µs (226–227 GB/s) | no FP32 overflow in the q/k norm and gate |
| #55 | 28.1 µs (224 GB/s) | gate halves keep subnormals (IEEE inline PTX) |
| SHA-1341 | 30.6–31.0 µs (204 GB/s) | **bench changed**: the timed launches no longer update states the warm-ups just touched; earlier times read 7–8% low; kernel unchanged |

### QSA indexer select, 262K context

| PR | time | note |
|---|---|---|
| #32 | 172.5 µs | radix select straight over the scores, keys in L2 |
| #32 | 67.9–71.5 µs (L2) / 115.0 µs (DRAM) | final design: a threshold search over 256 sorted samples, then an exact radix select |
| #36, #37 | 122.0–126.2 µs | hardened verify; ties placed by the GPU's own scores |
| #53 | 151.6–151.9 µs | **bench changed**: keys read from DRAM with L2 evicted; the base revision reads the same in the new bench |
| SHA-1319 | 135.0 µs | **bench changed**: L2 evicted by reading, not writing; no measurable difference at 262K, about 2% lower at 2,051 and 3% at 32K; kernel unchanged |

### QSA sparse attention (SHA-915 PR #82, SHA-1315)

| step | per launch | per step (12 layers) | decode at 4K |
|---|---|---|---|
| Original: 24 blocks, one block-wide reduction and two `expf` per position | 937 µs (verify, warm K/V), 1,954 µs in the graph | 23.5 ms | 17.5 tok/s |
| 32 lane groups per head, two keys per step, 16-byte FP8 loads, selection staged in shared memory, deterministic merge | 32.8 µs (verify), 42.0 µs in the graph | 0.50 ms | 28.8 tok/s |
| Tensor cores (SHA-1315): 128-slot splits per CTA, a KV head's 12 query heads on an m16 tile, QK on BF16 and PV on FP16 `mma.sync`, warps merged by register exchange, splits merged in order by the last CTA; one launch for all 5 MTP verify rows | 16.4 µs (verify, merged head; 14.4 before the review fixes, one run each, cause of the difference unresolved); 32.6 µs added in the graph, traced before the review fixes, against 43.5 µs for PR #82's kernel the same day (both under PDL) | 0.39 ms against 0.54 ms | 31.11 / 31.72 against 31.27 / 31.22 tok/s: no change beyond spread |

Checked with the f64 reference `qsa::sparse_attention` (error 6.52e-3, tolerance 1/64), the bit-exact GPU attention test, and compute-sanitizer
memcheck, racecheck, synccheck and initcheck (0 errors).

SHA-1315 (GB10 spark-5, CUDA 13.0, driver 580.178.04; runs `2026-12-30-SHA-1315-*` in sparkforge-probes): error 5.58e-3 for
one row, 6.66e-3 for the 5-row launch, each row bit for bit as its one-row launch, `_shared` bit for bit as the plain kernel.
In the MTP verify pass the 5-row launch adds 43.1 µs per layer against 178.1 µs for main's 5 one-row launches (about 1.6 ms
per round at 4K), and with `--token-by-token` ingest `--mtp 4` output equals plain decode on A/B prompts 0–3. "Added" is
a launch's end minus the later of its start and the previous kernel's end: under PDL a kernel's span includes its wait.

### Dense prefill

BF16 GEMM tile order (SHA-751): walking M down each weight tile when the activations fit in L2 gave 66–75 TFLOP/s, L2 groups of N tiles 64–72, a plain
N-major order 20–50. Prefill attention (SHA-828): the NaN guard costs about 2% (checking every V fragment in the product loop cost 25%, scanning every tile 10%).
The tile sweep is in Part 4.

Grouped NVFP4 routed experts (SHA-759, layer 47's replayed routes, 16,384 tokens, ms a layer): f32 atomics in expert
order 34.06; in N-group order 24.36; the same with one `float2` atomic per column pair 23.07; BF16 `bf16x2` atomics in
N-group order with twice the columns a group 21.08 (chosen). BM = 128 against 64 at 16K: 24.42 against 25.63.
SHA-1323, in one session: 21.29 before; `down` reading its token indices once and adding with `red` 18.50; and two
blocks per SM 17.29 (chosen, BM = 128), or 17.67 at BM = 64. SHA-1455, in one session: 17.46 before; `down` keeping 64 rows'
activations in shared memory over its N group 16.81 (chosen). Part 4 has the per-kernel rows.

### DFlash2 drafter (SHA-884)

82 launches a pass, one PDL-chained graph, 2,048-position window (probes `runs/2026-12-29-SHA-884-drafter-bench-3ctas`,
spark-5). Attention with 12 splits per KV head (two blocks per SM) against 18 (three), µs a layer with its merge:

| block rows | 12 splits | 18 splits (chosen) | whole pass, 12 / 18 splits |
|---|---|---|---|
| 5 | 57.2 + 9.7 | 60.8 + 4.1 | 8.50 / 8.54 ms |
| 8 | 95.7 + 4.1 | 86.6 + 4.1 | 9.35 / 9.36 ms |

The third block fills more of the SM but does not shorten the pass: attention is about 4% of it and waits on memory.

Those passes used the 12-bit `lm_head`. The shapes below were then chosen by alternating whole passes in one process, µs a pass
against the form not chosen (probes `SHA-884-pass-pairs/`, nothing else on the GPU or CPU):

| choice | 5 rows | 8 rows |
|---|---|---|
| two weight rows a warp for `fc`, `o_proj`, `down`, not one | −286 ± 11 | −550 ± 15 |
| their input staged in shared memory, not read through L1 and L2 | −235 ± 10 | −369 ± 28 (in tiles, as shipped from 7 rows) |
| the same for `ctx_kv` and `conv_deltas` | −48 ± 5 | −229 ± 25 |
| attention on the tensor cores from 7 rows | – | −142 ± 21 |

The 4-bit head takes 1.45 to 1.48 ms where the 12-bit one took 3.8. A pass now takes 5.94 ms at 5 rows and 6.34 at 8
(`runs/2026-12-29-SHA-884-pass-pairs-4`, which also shows that the same kernels compiled twice differ by up to 60 µs a pass).

### Decode step, whole model

| ticket | change | decode at 4K |
|---|---|---|
| SHA-774 | first Flash Next runtime | 17.4 tok/s |
| SHA-915 | QSA sparse attention rewrite | 28.8 |
| SHA-948 | PDL: kernels start weight streams during the predecessor's last wave | 29.9 |
| (next) | SHA-941, SHA-942, SHA-943, SHA-804 and then fewer bytes (SHA-916) | floor is about 35.8 tok/s at 262.6 GB/s |
| SHA-775 | MTP speculative decoding, k = 4 drafts and a 5-row verify pass | 42.7 tok/s on the 8 A/B prompts (plain decode 31.3 on the same; vLLM MTP k=4 51.6), `aa5fe9b` |

## Part 3. Kernel catalog (moved from the README)

What each generated kernel does. All compile for `sm_121a` with NVRTC 13 and match the CPU reference.


- `rmsnorm` — one CTA per row, 16-byte vector loads, thread count chosen so `hidden = threads × iters × 8` exactly.
- `rmsnorm`, `rope_kv_append`, `residual_add`, `silu_mul` and `embed_gather` take one row per `blockIdx` (y, or x for
  `rmsnorm`): one row in a decode step, one per prompt token in prefill, so a prompt row is computed exactly as a
  decode step computes it.
- `rope_kv_append` — NeoX RoPE on q/k in the fused QKV buffer, fused with K/V cache append. `inv_freq` is a
  host-computed `__constant__` table (HF's f32 formula, plus Llama 3 scaling); sin/cos use double `sincos`
  because fast-math `__sincosf` loses accuracy at large angles (error 0.55 at position 131071 before the fix).
- `attn_decode_split` + `attn_decode_combine` — GQA-aware flash-decoding. One CTA per (kv_head, split) serves
  all query heads in the group, so each K/V row is read once per split. Split count is chosen so
  `kv_heads × splits ≥ 2 × 48 SMs`.
- `silu_mul` — fused SwiGLU on the fused gate/up output. `verify` checks every row of the manifest's grid (one per
  prefill token on Flash Next), each against its own largest value, then one row launched alone, which is what it times.
- `residual_add` — in place, summed in f32.
- `embed_gather`, `argmax_advance` — the step's token lookup and greedy choice on the GPU; `argmax_advance` also
  records the token and advances the device-side position, so one captured graph replays every step.
- `dflash_attn_m<rows>` + `dflash_attn_merge` — the drafter's windowed attention: every block row attends to the last
  2,048 positions and to the whole block. One block per (KV head, split) serves all 4 × rows query rows. From 7 rows it
  runs on the tensor cores (`mma.sync`). It returns at once if the position on the device is not one of the model's. After
  vLLM's `dflash_attn.cu`.
- `dflash_conv_in`, `dflash_conv_out`, `dflash_block_append`, `dflash_context_append`, `dflash_rotary`, `dflash_topk`,
  `dflash_topk_merge`, `dflash_select` — the drafter's convolutions with their norms, its ring cache and its candidate
  selector, with vLLM's BF16 rounding points. `dflash_embed` and `dflash_select` take an anchor outside the vocabulary as a
  row of zeros (SHA-1483: these checks cost the pass nothing measurable).
- `gemv_<linear>` — one kernel per projection with its own N, K, rows-per-warp, and grid; weights streamed with evict-first loads.
- `gemv_<linear>` for NVFP4 weights — BF16 activations against 4-bit weights (W4A16), reading the weight loader's
  tile layout (FlashInfer's `GemvBf16Fp4Sm12x` design, re-derived for GB10): one `cvt.rn.f16x2.e2m1x2` per weight
  byte, f32 accumulation, no shared memory. K is split across blocks until about 20 warps per SM are busy, and the
  last split to finish each tile sums the partials in a fixed order in the same launch, so the result is bitwise
  reproducible. Routed experts get one launch for all active experts, with expert ids read from the GPU.
- `gemv_<linear>` for MXFP8 weights — BF16 activations against E4M3 weights with a power-of-two (UE8M0) scale per 32
  (W8A16), reading the checkpoint's row-major layout as stored: one output row per warp, 16 weight bytes per lane per
  evict-first load, two `cvt.rn.f16x2.e4m3x2` per 4 bytes, each block scale split between the weights and the
  16-element sums so nothing overflows or flushes to zero early under fast math, f32 accumulation with an f64
  fallback for huge chunk sums. Projections that share an input (Flash Next's GDN `in_proj_{qkv,z,a,b}` and sparse-attention
  `q/k/v/indexer` projections) are planned as one GEMV over their stacked rows.

- `gemv_hc_down_inject`, `gemv_hc_down_final`, `gemv_hc_up` — Flash Next's HyperConnection mixer as two kernels, following
  the fork's `GatedResidual` and its BF16 rounding points. Down: the pending combine (`state + 2 sigmoid(inj/4) block`),
  the grouped Gemma RMSNorm of each 2560-wide stream and the merged 324-row down GEMV, split by stream with a
  deterministic last-CTA merge. Up: scaled SiLU (`x/4`), the up GEMV, sigmoid and the gated mean over the 4 streams, with
  the gate logits kept in registers.
- `gemv_lm_head_draft` and, with `--verify-rows`, `gemv_lm_head_draft_m<M>` (only with `--draft-head`) — the dense NVFP4
  GEMV over a 4-bit copy of a BF16 `lm_head`, for a drafter. The loader makes the copy (`load_plan::quantize_nvfp4`): vLLM's
  global scale, and per 16 weights the E4M3 scale with the least squared error among the 8 around the block's largest value.
  Only drafts read it: every MTP draft of `generate --mtp` by default (SHA-1484), and the DFlash2 drafter. In a traced MTP round a launch
  takes 1.58 ms (median of 75, `runs/2026-12-30-SHA-1484-round-nsys`). Alone on spark-5 it takes 1.491 ms at one row (240 GB/s) and 1.44 to
  1.60 ms at 2 to 8 (sparkforge-probes `runs/2026-12-29-SHA-884-head4-pr-bench`), against 3.8 ms for the 12-bit head.
- `hc_down_pre_m<M>`, then `gemv_hc_down_inject_m<M>` or `gemv_hc_down_final_m<M>` (M = 2..8, only with `--verify-rows`) —
  the HyperConnection down for the M tokens of a speculative verify pass, as two kernels. The first combines and
  normalizes each token's 4 streams once, one CTA per token and stream. The second runs one CTA per output row, which
  loads its weights once and takes their dot product with every token's normalized streams. Each token gets the M = 1
  kernel's bits. Buffers the previous kernel writes are not declared `__restrict__`: `ptxas` 13.0.88 moved loads of such
  a parameter above the PDL wait. Since SHA-1466 no waiting kernel declares step data that way or reads it with
  `__ldg`, because the promise of constant data is false while the kernel before still runs (`tests/pdl_inputs.rs`). Both launches together, inject, 12-bit weights: 31.5 µs at M = 5 and 36.7 µs at M = 8,
  where the single kernel before took 52.6 and 77.0 (spark-5, CUDA 13.0.88, isolated plain launches, SHA-1336). SHA-1432 sums all
  tokens and streams together, here and in `gemv_hc_up_m<M>`: 28.7 and 32.4 µs for the down pair, 30.4 and 31.8 for the up.
- `gemv_<linear>_m<M>`, `moe_router_m<M>`, `moe_mixed_gate_up_m<M>` and `moe_mixed_down_m<M>` (M = 2..8, only with `--verify-rows`) — the
  decode kernels for the M tokens of a verify pass. Each weight is read, and each NVFP4 weight decoded, once for all tokens, and every token gets the M = 1
  kernel's bits. MXFP8 sums run in f32, and a warp repeats its rows with the f64 fallback only if a chunk sum needs it. The router
  ranks each token on its own warp. SHA-1432 cut `gdn_out_proj` from 101.3 to 76.8 µs at M = 8, the two MoE launches from 424.2 to 396.0 at
  M = 5 and 739.8 to 708.8 at M = 8, and the router from 32.8 to 25.0 at M = 8 (spark-5, CUDA 13.0, timed alone).
- `gdn_recurrence_m<M>` and `gdn_state_fold` (M = 2..8, only with `--verify-rows` or `--mtp`) — the Gated DeltaNet recurrence for a verify
  pass's M tokens in one launch. How many of the tokens will be accepted is not known yet, so the launch leaves the stored state alone
  and logs each token's update (one decay a head, k and d; 49,344 B a token and layer). The next launch first applies the accepted
  updates, stores that state and runs its own tokens; `gdn_state_fold` applies them when no pass follows, and whatever reads the state
  outside a pass must run it first. Same bits as one-token launches. 46.7 µs at M = 5 and 56.9 at M = 8, against 31.0 for each
  one-token launch (spark-5, CUDA 13.0, SHA-1432). `generate --mtp` launches it once per
  layer and pass (SHA-1493), which took a 4-draft round from 61.0 to 57.9 ms; `state_select` copies the accepted count and no GDN state.
- `gemv_gdn_in_proj` (conv1d epilogue) and `gdn_recurrence` — Flash Next's Gated DeltaNet decode as two kernels per layer,
  following the fork's decode path and its BF16 rounding points. The fused MXFP8 input projection runs its 10,240 q, k
  and v rows through the depthwise causal conv1d (kernel 4) and SiLU and shifts the BF16 conv state. The recurrence runs
  one CTA per value head (48 x 16 warps): q and k L2 norms, the gates `g = -exp(A_log) softplus(a + dt_bias)` and
  `beta = sigmoid(b)`, the gated delta rule on the 128 x 128 FP32 state (`h = exp(g) h; h += beta (v - h k) k^T`, the
  residual from the decayed state, as the fork computes it), then the gated RMSNorm `o rstd w sigmoid(z)`. Unlike the
  fork, the L2 norms, the RMS norm and the gate stay finite wherever their true values are: the sums of squares are
  rescaled by exact powers of two, and g is formed as `-exp(A_log + log softplus)` from an exact `a + dt_bias` (its
  sides at ±20 chosen from that exact sum, its halves and low part kept subnormal under fast math). The
  delta-rule update itself is plain FP32, as in the fork (`v - h k` can overflow for a state near 2^127).
  Both take separate input and output state pointers, so a step can write a second slot for rollback.
- `gemm_<linear>` — BF16 prefill GEMM (C = A · Wᵀ, f32 accumulation) with the prompt length as an argument: a
  `cp.async` pipeline into shared memory padded 16 bytes per row, `ldmatrix`, `mma.sync m16n8k16` on 64x64 or 64x32
  warp tiles, tiles walked down M when the activations fit in L2. `lm_head` runs once at prefill, for the last position,
  as the decode GEMV.
- `attn_prefill` — causal prefill attention, FlashAttention-2 style: each warp owns 16 query rows with its Q fragments in
  registers, K/V tiles stream from the decode KV cache through a `cp.async` pipeline that reuses the Q tile's shared
  memory, `mma.sync m16n8k16` for Q·Kᵀ and P·V (`ldmatrix.trans` for V), fp32 online softmax in exp2. Prompt rows start
  at any cache position, so long prompts run in chunks. Tiles (128 query rows × 64 keys, 2 stages, 70,144 B for
  `head_dim` 128) are planned for resident warps per SM, then K/V reuse. A masked key's probability is 0, but
  0 × NaN is NaN, so `v_nonfinite` first flags whether the V range holds a value that isn't finite. Almost never:
  then attention runs unchanged. If it does, each tile zeroes such values at its barrier, and the rows that attend
  one are NaN there.

- `qsa_index_prep`, `qsa_index_select` — the QSA indexer of Qwen3.8 Flash Next, one decode row (semantics from b12x's
  `attention/qsa/reference.py`, Apache-2.0). `qsa_index_prep` Gemma-RMSNorms the 4 index-query heads with one shared
  weight and applies partial NeoX RoPE (64 of 128 dims), puts the raw index key in a 4-slot ring, and when a group of
  4 positions completes writes its representative (the mean of the 4 raw keys from IEEE-rounded f32 adds and a divide
  that keep subnormals, normalized and rotated at the group's first position) to the bf16 compressed cache.
  `qsa_index_select` scores every completed group as `Σ_h relu(q_h·k_g)/√128` across 96 CTAs; the last CTA to finish selects the best 512 exactly, by a 64-bit key of
  score and inverted group id (an exact tie goes to the lower id): it searches 256 sorted samples for a threshold
  with 512 to 3,840 keys above it, compacting them as it counts, radix-selects the best 512 in shared memory and
  sorts them. The output is 2,051 token positions: 4 per group in score order, the trailing tokens, then -1.

- `moe_router` — MoE routing for one decode row: the BF16 router GEMV (one warp per expert), then the last CTA ranks
  the logits by a 64-bit key of logit order and inverted expert id (an exact tie goes to the lower id) and writes the
  top-k ids in rank order and their softmax weights (renormalized over the selection with `norm_topk_prob`, as vLLM's
  `FusedMoE` does for Qwen3-MoE, Qwen3-Next and Flash Next).
- `moe_gate_up`, `moe_down` — a BF16 MoE layer without a shared expert (Qwen3-30B-A3B) in two launches after the
  router: grouped gate/up with SiLU fused (one warp per slot and row, gate and up rows together), then grouped down
  with the weighted combine fused (one warp per output row, slots summed in order).
- `moe_mixed_gate_up`, `moe_mixed_down` — Flash Next's layer (fusion F9, PR #39, SHA-842) in two launches after
  the router, three in all: routed NVFP4 and shared MXFP8 gate/up with SiLU in the epilogue plus the shared gate's
  sigmoid, then routed and shared down with the weighted combine in the last arrival's reduce. This is the path in a
  current Flash Next trace (`MoePath::MixedFused`). The earlier composition, which the planner keeps as the
  `MoePath::Composed` fallback for widths that are not whole 64-row tiles, used grouped NVFP4 routed GEMVs, MXFP8 shared GEMVs,
  `silu_mul` over all 11 slots and `moe_combine`: seven launches, 160.9–162.1 µs in the PR #39 session against 142.1–148.3 µs
  for the three-launch layer (history in Part 2).

- `quant_fp4_rows`, `gemm_moe_gate_up_fp4`, `gemm_moe_down_fp4`, `gemm_moe_down_fp4_ordered`, `moe_prefill_combine` —
  grouped NVFP4 W4A4 prefill of the routed experts (SHA-759), on `mma.sync kind::mxf4nvf4 m16n8k64` over the decode
  GEMV's packed experts. Each token is quantized to NVFP4 once per layer (gate and up share one `input_scale` per
  layer); `gate_up` runs every expert's M-tiles (a host-built route table) with SiLU·mul and the requantization by the
  tile's own expert's `down` `input_scale` in an epilogue staged in shared memory (the gate warps write their values and
  the up warps replace them with SiLU(gate) × up); `down` reads its rows' token indices once, then adds each routed row
  into its token's BF16 accumulator with `bf16x2` atomics that return nothing (`RED`), one N group of 128-column tiles a launch.
  Where two such blocks fit on an SM (Flash Next), a `down` block keeps 64 rows' whole activations in shared memory and walks the
  N group, streaming only weights, and the group is at most 5 tiles with an accumulator slice in a third of the L2 (SHA-1455).
  Otherwise (Inkling 2 mini) a block takes one N tile, gathers its rows for each k-block, and the slice may take half the L2. The ordered twin stores f32 rows and `moe_prefill_combine` adds them in slot
  order and rounds once, so `verify` can check bitwise repeats. BM is 128 at 256 or more rows per expert, else 64, and
  each GEMM block takes at most 50,176 B of shared memory and 128 registers a thread, so two share an SM. At BM 128 `gate_up`
  instead runs one 512-thread block an SM that takes two adjacent gate/up pairs over the same token rows (3 stages, 93,184 B;
  SHA-1588), so each row tile is copied once for 256 output columns.
  The MoE-layer call below runs them on a route table built on the device.

- `gemm_moe_router`, `moe_prefill_topk`, `moe_route_count`, `moe_route_scan`, `moe_route_scatter`,
  `quant_mx8_fp4_rows_gate`, `gemm_shared_act`, `gemm_shared_down_gated` — the rest of Flash Next's MoE layer at prefill (SHA-777;
  the shared expert on its own MXFP8 weights since SHA-1349, in three kernels since SHA-1429), around the grouped routed experts above. `moe_prefill::layer` is one checked call per layer:
  every buffer, the plan and the compiled source are checked before its first launch, then it runs
  1. `gemm_moe_router`, the BF16 prefill GEMM with f32 output, for the router logits `[T][512]`;
  2. `moe_prefill_topk`, one warp per token, ranking with the decode router's key (ties to the lower id, NaN above
     every number) and weighting as the decode router does;
  3. `moe_route_count`, `moe_route_scan` and `moe_route_scatter`, a counting sort in blocks of 32 tokens that writes
     the route table `RouteTable::build` would, bitwise;
  4. the shared expert on the MXFP8 buffers decode reads: `quant_mx8_fp4_rows_gate` quantizes x to
     MXFP8, and to the routed experts' NVFP4 (SHA-1457), and computes each token's gate (the sigmoid of a dot product with
     the BF16 x) in one read of x; `gemm_shared_act`, the gate·up GEMM, applies SiLU and quantizes the activation before writing it; `gemm_shared_down_gated` multiplies its output by the gate and seeds the
     accumulator with it;
  5. the grouped routed experts, whose `down` adds into that accumulator.
  Rounding both inputs of the shared GEMMs to E4M3 matches vLLM's prefill; decode keeps BF16 activations. Until SHA-1349
  these GEMMs ran on a BF16 copy of the weights (471,859,200 B for 48 layers). The router GEMM shares the dense BF16
  GEMM template, with an f32 output type.
  `engine::chunk::ChunkRunner` calls it.
  Until SHA-1429 step 4 was six launches: `quant_mx8_rows`, `gemm_shared_gate_up`, `silu_mul`, `quant_mx8_rows`,
  `gemm_shared_down` and `moe_prefill_shared_combine`. The three folded kernels keep every rounding of the six, so `verify` and
  `load-weights --check-moe-prefill` still run the six and require the same bytes. The layer call launches none of them, and since
  SHA-1457 not `quant_fp4_rows` either.

- `quant_mx8_rows` and `gemm_<linear>` for MXFP8 linears (SHA-776) — dense prefill GEMMs for `gdn_in_proj`, `gdn_out_proj`,
  `qsa_in_proj`, `qsa_o_proj`, `shared_gate_up` and `shared_down`. The quantizer turns BF16 activation rows into E4M3
  with a power-of-two (UE8M0) scale per 32 values; the GEMM multiplies them by the checkpoint's own MXFP8 weights, the
  layout the decode GEMV reads, with the scales applied by `mma.sync`. One 128 × 128 × 64 tile for every shape, two blocks per SM.
  `prefill::mx8_quantize` and `prefill::mx8_gemm` check every operand before launching.
  `engine::chunk::ChunkRunner` calls the GEMMs for GDN and QSA, but not the quantizer: since SHA-1457 the kernel before each GEMM writes
  its rows in MXFP8 (`gdn_prefill_mx8`, `hc_prefill_up_mx8`, `qsa_prefill_attention_mx8`), with the bytes the quantizer would give.
  At 16,384 tokens those forms take 3.49, 2.06 and 13.5 ms, against 4.77, 2.77 and 14.6 for the BF16 forms and their quantizers.
  `moe_prefill::layer` runs the two shared shapes with the folded epilogues above, which come from the same template.

- `embed_prefill`, `ple_prefill_gather`, `gemm_ple_key_proj`, `gemm_ple_value_proj`, `ple_prefill_apply`,
  `ple_prefill_commit` — Flash Next's token embedding and PLE stage over a prompt chunk (SHA-1364), with decode's BF16
  rounding points. `ple_prefill_apply` gates, normalizes, convolves and adds in one kernel: a block walks every third
  token of one stream, so the convolution's earlier taps stay in registers. It writes the chunk's last 9 normalized rows
  to a scratch buffer, and `ple_prefill_commit` moves them into the history ring once the chunk has read it.
  `input_prefill::InputPrefill` checks every buffer before launching. 16,384 tokens: embedding 1.90 ms, PLE stage 19.89 ms
  (`knowledge/playbooks/ple.md`).
  `engine::chunk::ChunkRunner` calls it.
- `ple_prefill_rows` — a prompt chunk's PLE rows copied on the GPU from the resident table (SHA-1458), with the host
  `PleHash`'s hash and `ple_prefill_gather`'s layout, for `generate --ple resident`, `--mtp` and `--drafter` prompts. 16,384 tokens:
  144 µs on a 0.7 MB synthetic table that stays in L2 (probes `runs/2026-12-31-SHA-1458-verify-bench`, spark-5, `7d9d957`);
  in a real prefill its time is inside the chunk's. The cold prose prompt took 2,605 and 2,685 ms with it, 2,811 to 2,815 on disk.

- `hc_prefill_combine_down`, `hc_prefill_up`, `hc_prefill_unpack`, and with `--hc-exact` `hc_prefill_combine` and `hc_prefill_down` in place of the first — Flash Next's HyperConnection mixer over a
  prompt chunk (SHA-1360). The exact kernels have decode's BF16 rounding points: `combine` adds the pending block output and writes one norm
  factor per stream; `down` and `up` rebuild the normalized values from those, so the normalized streams are never written.
  A `down` block owns 128 tokens of one stream, and the last of a tile's four blocks adds their partial sums in stream
  order. With 12-bit down weights, `unpack` first rebuilds one mixer's BF16 weights in a buffer all mixers share.
  `hc_prefill::HcPrefill` checks every buffer before launching. 16,384 tokens, exact: 8.4–8.9 ms a mixer, 0.80–0.85 s over 96
  (`knowledge/playbooks/hyperconnection.md`).
  By default (SHA-1380, SHA-1430) `hc_prefill_combine_down` replaces `combine` and `down`: one read of the
  streams, with each stream's norm factor applied to its sums at the end, after the BF16 rounding. 16,384 tokens: 4.70 ms
  against 3.41 + 2.82 ms.
  Since SHA-1597 streams that only mixers read lie in tiles, `[token / 128][stream][column / 32][token % 128][column % 32]`, so a block reads 8 KB
  pieces. The one pass reads its down weights from a scratch copy in the order of its steps, which `hc_prefill_unpack` writes with 12-bit storage and
  `hc_prefill_repack` with BF16 storage. The output bits are the same: 4.38 ms against 4.69. Streams that another stage reads keep their rows, and so do
  the exact kernels.
  Since SHA-1621 a layer's attention mixer stores no streams (`hc_prefill_combine_down_skip`), and the layer's MoE mixer adds both pending block outputs to
  what the attention mixer read (`hc_prefill_combine_down_two`), with the same bits. The layer's two mixers take 12.44 ms at 16,384 tokens against 12.85
  (probes `runs/2027-01-02-SHA-1621-forms1-auto-main` to `-forms5-auto-change`). Layers that a drafter taps store at both.
  The attention mixer's `up` runs as `hc_prefill_up_mx8` (SHA-1457), which writes the MXFP8 rows that GDN's or QSA's input
  projection reads instead of BF16. The MoE mixer's stays `hc_prefill_up`: the router and the shared expert's gate need the BF16 rows.
  `engine::chunk::ChunkRunner` calls it. With `--mtp` the plan holds the exact kernels too, for the MTP layer's blocks (below).

- `gemm_mtp_fc`, `gemm_mtp_qsa_in_proj` — the BF16 products of Flash Next's MTP layer over a block of up to 2,048 prompt
  positions (SHA-1433). `gemm_mtp_fc` serves both input projections: `fc_embedding` at one row a position and `fc_hidden` at four.
  `engine::mtp_blocks` runs them after the prompt's last chunk: `mtp_input_norm`, the two projections, `mtp_input_add`, the exact
  mixer, the attention input projection, then `qsa_prefill_prep` writes the layer's keys, values and index. Nothing after the last
  cache write runs. At a block's size, 8,192 × 2,560 × 2,560 takes 1.57 ms (68.4 TFLOP/s) and 2,048 × 13,952 × 2,560 takes 2.34 ms
  (62.4) (`verify --mtp 4 --bench` at `a3f66e7`, probes `runs/2026-12-29-SHA-1433-kernels-bench`).

- `engine::chunk::ChunkRunner` — not a kernel: it runs a Flash Next prompt chunk through every stage in decode order
  (SHA-1361), writing decode's own caches, recurrent states and histories, so decode continues from them. After the
  prompt's last chunk the final mixer and the head run on its last row with decode's kernels; every other stage has a chunk
  kernel. `generate` runs its prompt this way, in chunks of up to 16,384 tokens. Each chunk is captured as one CUDA graph at
  its own token count and launched once, while the host reads the next chunk's PLE rows. `--token-by-token` runs the prompt
  through the decode graph instead, as before; it is the reference for decode's own arithmetic. **Three stages do not compute decode's function.** A chunk's GEMMs round activations as the checkpoint was
  quantized and decode's GEMVs keep them in BF16: GDN's and QSA's projections (FP8 against BF16) and the routed experts (FP4
  against BF16). The one-pass mixer applies its norm factor after a BF16 rounding, and decode before it (SHA-1430). `tests/prefill_chunk.rs` therefore compares the runner, on a small random model with the routed experts zeroed,
  with decode's kernels run token by token on projection inputs that host code rounded to FP8 and on the one pass's sums, also from host code. On spark-5 layer 0's state agrees
  within 0.0005 of its rms, and the logits at the last token and after 7 more within 0.023. Against decode as it runs, the
  logits differ by up to 0.27, and decode with those roundings by up to 0.26. The routed experts are compared with a
  **W4A4 reference**: decode's own MoE kernels with the experts' inputs rounded to FP4 by host code. Given the rows that a chunk's
  MoE stages read, the reference is 0.021 to 0.023 of the output's rms from what the chunk wrote, in every layer, and decode's
  W4A16 is 0.10 to 0.11 from it. Whole prompts agree less, because a difference of under 1% in an expert layer's input can move FP4
  codes or pick another expert at a near tie: with random experts in all four layers, the logits differ by a median of 0.20 of what the
  experts add (12 prompts), and with experts in one layer by 0.03 to 0.11. Single prompts range further, with the exact mixer as much as
  with the one pass, so the test judges medians. `ChunkRunner::run_watched` hands a check each stage's buffers while they hold its values.

  **On the checkpoint** (spark-5, 2026-12-29, `68e7b0e`; 100 and 1,024 tokens at `3a4e7de`, whose Flash Next kernels are the same byte for
  byte; sparkforge-probes `SHA-1361-flash-next-prefill`, `checkpoint/layers-full.log` and `layers-main.log`): distances of a chunk's layers
  from decode's kernels with rounded inputs, on the rows that the chunk read, as parts of the output's rms. In brackets, how many times
  farther decode as it runs is, at the closest layer.

  | layers | prompt of 1 token | 100 and 1,024 | one chunk of 16,384 | the token after it |
  |---|---|---|---|---|
  | 36 GDN | 0.001 to 0.012 (2.9) | 0.004 to 0.010 (5.1) | 0.004 to 0.008 (5.5) | 0.001 to 0.013 (3.2) |
  | 12 QSA | 0.000 (458) | 0.003 to 0.009 (14.0) | 0.003 to 0.009 (17.6) | 0.000 to 0.010 (5.8) |
  | 48 MoE, from the W4A4 reference | 0.011 to 0.029 (2.5) | 0.010 to 0.028 (2.5) | 0.009 to 0.027 (2.5) | 0.010 to 0.027 (2.3) |

  The state of GDN and QSA agrees within 0.0005 of its rms, and within 0.031 over the worst 128 values in a row. GDN and QSA are replayed on
  every row, MoE on up to 256 rows of a chunk. For one-token chunks the MoE rows are 64 such chunks', because one row says little: on
  the small model one of them was only 1.9 times closer to the reference than W4A16 was, by chance, and 64 of that layer 5.1 times. For
  the MoE layers the test measures from the reference, so decode as it runs is at least 1.2 times as far from the chunk as the chunk is
  from the reference (triangle inequality; not measured directly).
  Whole prompts of up to 16,385 tokens (2026-12-28, `f0842da`, `comparison.log`) leave the same position and token history as token by token and pick the same next token as the W4A4
  reference at all six lengths, but their logits differ from it by 0.02 to 0.24 of their rms. That comparison cannot tell W4A4 from W4A16:
  only cutting a prompt in two moves the logits by 0.17 to 0.31. The HyperConnection mixers were not compared this way.
  `the_checkpoint_s_layers_match_decode_s_on_the_same_rows` repeats the check, if `SPARKFORGE_FLASH_NEXT_CHECKPOINT` and
  `SPARKFORGE_FLASH_NEXT_PROMPT` are set (it fails if only one is); it needs the whole GPU memory. It also takes a prompt of 16,385
  tokens and replays GDN and QSA in the one-token chunk after the first 16,384, from the state that those left; with
  `SPARKFORGE_FLASH_NEXT_LENGTHS=1,16384,16385` it replays the full chunk too (17 minutes). Where decode leaves
  values of earlier tokens alone, the chunk must too, to the bit: rounding alone moves some rows of whole prompts' QSA keys by as much as
  their rms, so comparing whole prompts' state would not show a wrong row.
  `the_checkpoint_s_prompts_match_token_by_token_references` makes the same checks of its longest prompt, and fails if a prompt's
  logits, or those after 7 more tokens (decoded with rounded inputs, and as decode runs), are farther from the rounded reference than about twice what was measured at the prompts'
  ends, or if the reference finds the chunk's token much less likely than its own. On the checkpoint, prompts of 1 and 100 tokens
  pass it (`prompts-main.log`): with the experts on, the logits are 0.030 and 0.195 of their rms from the W4A4 reference, and at most 0.283 after
  up to 7 more tokens. With the one-pass mixer as the default (`777fcc3`, SHA-1430) both checkpoint tests pass again: the same prompts are 0.026
  and 0.249 away, and at most 0.314 after up to 7 more tokens, where one of 28 steps picks another token, 1.25 less likely in log probability (limit
  2.0); each MoE layer is at least 2.42 times closer to the W4A4 reference than W4A16 is
  (sparkforge-probes `SHA-1430-one-pass-accuracy/checkpoint-prompts.log`, `checkpoint-layers.log`).

  At `3947c16` (2026-12-31, sparkforge-probes `SHA-1361-flash-next-prefill`, `checkpoint/prompts-full.log`; `cpu_shared: yes`, so it gives no
  times) it passes with prompts of 1, 16,384 and 16,385 tokens. Distances of the logits from the reference with the same rounding:

  | prompt | experts on, from W4A4 | after up to 7 more tokens | experts zeroed, from FP8 | after up to 7 more tokens |
  |---|---|---|---|---|
  | 1 token | 0.025 | at most 0.296 | 0.044 | at most 0.110 |
  | 16,384 | 0.250 | at most 0.440 | 0.140 | at most 0.088 |
  | 16,385 | 0.226 | at most 0.381 | 0.065 | at most 0.100 |
  | limit | 0.5 | 0.5 | 0.25 | 0.25 |

  After the 16,384 tokens, with the experts on, the chunk picks another token than the reference, 0.5 less likely in log probability (limit
  2.0). The chunk is about as far from itself: a second run moved its logits by 0.237 and cutting it in two by 0.265 (see below). Four of the 84
  steps after the prompts also pick another token, at most 0.625 less likely.

  **Repeated runs differ.** The same prompt can give other tokens at temperature 0. On the small random model a second run gives
  the same bits with the routed experts zeroed, in 9 of 9 cases, and never with them on. The cause is `gemm_moe_down_fp4`,
  which adds the experts' rows to a BF16 accumulator in the order they finish in (`Combine::Atomic`), rounding at each add (SHA-1477).
  At 100, 1,024 and 4,096 tokens, in 3 processes at `920863c`, all 81 repeats differed from their process's first run with atomic adds, and
  none of 81 with `Combine::Ordered`, which sums a token's rows in f32 in slot order and rounds once, and changes nothing else in the
  chunk. In each of the 81 the first difference was layer 0's MoE output, on equal inputs. That puts the difference in `down`'s adds. That
  their order is what varies is an inference from the kernel: on equal inputs nothing else in an atomic add can change between runs. A
  fixed order that rounds at each add, as the atomics do, was not run. The real checkpoint does the same at 100, 1,024 and 16,384 tokens
  (`60dba44`): 27 of 27 repeats differ with atomics, 0 of 27 with a fixed order (sparkforge-probes `SHA-1477-fixed-order-down`:
  `review1-repeats.txt`, `repeats-checkpoint.txt`; the test is `a_chunk_repeats_exactly_if_the_experts_rows_are_added_in_a_fixed_order`).
  The chunk plan picks the order (`ChunkPlan::with_combine`): atomics, or the fixed order with `generate --repeatable` (SHA-1546).

- `qsa_prefill_prep`, `qsa_prefill_select`, `qsa_prefill_attention` — Flash Next's sparse attention over a prompt chunk
  (SHA-757), between the MXFP8 GEMMs of its projections. `prep` appends K and V in FP8 and writes the index queries and the
  compressed keys. `select` picks each token's best 512 groups and writes one list per 4 neighbouring tokens, each entry with a
  bit per token that wants the group. `attention` reads that union once per K/V head and masks each token to its own groups. The
  caches are bitwise what decode leaves. The tile layout follows SGLang's `sparse_gqa_prefill_sm120.cuh` (Apache-2.0).
  `qsa_prefill::QsaPrefill` checks every buffer before launching. 16,384 tokens: 15.6 ms a layer, 0.187 s over 12
  (`knowledge/playbooks/qsa-attention.md`). The attention scales the FP32 scores, not the query, as decode does (SHA-1407); the
  time did not change. `engine::chunk::ChunkRunner` calls them, with `qsa_prefill_attention_mx8` in place of the last: the same kernel,
  writing its output in MXFP8 for `gemm_qsa_o_proj` (SHA-1457).
- `gdn_prefill` — Flash Next's Gated DeltaNet layer over a prompt chunk (SHA-778), from the raw rows of `gemm_gdn_in_proj` to the
  input of `gemm_gdn_out_proj`: convolution, SiLU, norms, gates, recurrence and gated norm in one launch, one block per value
  head. It solves 16 tokens at a time with TF32 tensor-core products and keeps the FP32 state in registers. Decode's BF16
  rounding points are kept (q, k and v after SiLU, the core output `o`, the output `y`). H0 (the state before a block) and the
  block's updates, inverse and output matrix round to TF32 on their way into those products, so results match decode's within
  rounding, not bit for bit. A chunk split at a multiple of 16 tokens gives the same bits as the whole one.
  Three extremes that `gdn_recurrence` handles are not supported: a state above about 2^120 over the largest scaled key or query
  value, updates that shrink a head's state more than 32 times within 16 tokens, and a query so nearly orthogonal to a head's
  state that every output cancels to less than about 2^-11 of its terms. `gdn_prefill::GdnPrefill` checks every
  buffer before launching. 16,384 tokens: 3.49 to 3.58 ms a layer, 126 to 129 ms over 36 (`knowledge/playbooks/gdn-recurrence.md`).
  A chunk runs `gdn_prefill_mx8`, the same kernel writing its output in MXFP8 for `gemm_gdn_out_proj` (SHA-1457), in the same time.
  `engine::chunk::ChunkRunner` calls it.

Not built yet: W4A16 (AWQ/GPTQ) decode GEMVs (SHA-748).

## Part 4. Detailed measurement notes (moved from the README)

**Stale (SHA-1341):** isolated times here of short kernels whose weights rotate read up to about 13% low, because some copies were
still in L2. `knowledge/bench-timing.md` has each row's error and new time. Flash Next's MoE layer times here were also taken over 3 expert sets,
which partly stay in L2 (SHA-804): today's bench reads 167 µs.

One DGX Spark, GB10 (cc 12.1), CUDA 13.0, driver 580.178.04, 2026-11-20, with another vLLM engine resident on
the same GPU (idle during the run). `verify --bench`; times are isolated kernels, back-to-back launches,
no CUDA graph.

| Kernel (Llama 3.1 8B BF16) | Max error | µs | GB/s |
|---|---|---|---|
| `gemv_lm_head` (1.05 GB of weights, cleanest bandwidth number) | 3.8e-3 | 4286 | 245 |
| `gemv_gate_up_proj` | 3.8e-3 | 951 | 247 |
| `gemv_down_proj` | 3.6e-3 | 500 | 235 |
| `attn_decode` split+combine, seq 32768 | 3.7e-3 | 603 | 223 |
| `rmsnorm`, `rope_kv_append`, `silu_mul` | ≤3.8e-3 | 2–4 each | launch-bound |

- **Correctness:** every generated kernel is within 3.8e-3 of the f64 reference on both example models
  (tolerance 1/64 ≈ two bf16 ulps). RoPE is checked at positions up to `max_position_embeddings - 1`.
- **Speed:** the summed kernel times give 12.4 tok/s for Llama 3.1 8B BF16 at a 32K context (planner ceiling 12.2)
  and 24.7 tok/s for Qwen3-30B-A3B run in BF16 (ceiling 25.3). The BF16 GEMV is already at about 90% of the
  273 GB/s spec, so the remaining decode gains come from fewer bytes (NVFP4/W4A16) and fewer launches, not a
  faster BF16 GEMV. Run-to-run variation was about 2%.
- **ptxas (`-Xptxas -v`, nvcc 13.0):** `gemv_down_proj` at K=14336 spills 8 bytes; `attn_decode_split` with GQA
  group 8 uses exactly 128 registers, the `__launch_bounds__(256, 2)` cap, so group 16 would spill.
- Small MoE GEMVs are latency-bound (`gemv_router` 95 GB/s; each BF16 expert GEMV is a separate launch). The NVFP4
  expert GEMVs cover all top-k experts in one launch.

**End-to-end decode** (`generate`, Llama 3.1 8B BF16, spark-5, CUDA 13.0, 2026-11-26, the GPU otherwise idle; one CUDA
Graph per step, 32 replays timed at each context, 14.96 GiB loaded in 8 s):

| Context | Measured | Planner ceiling | Sum of isolated kernel times |
|---|---|---|---|
| 1K | 15.5 tok/s (64.7 ms) | 15.5 | 15.5 |
| 4K | 15.0 tok/s (66.5 ms) | 15.1 | 15.6 |
| 32K | 12.1 tok/s (82.4 ms) | 12.2 | 12.2 |

The first 24 steps' logits match the CPU reference on the real weights (worst 1.37e-2, tolerance 1/64), and the greedy
tokens match its argmax in 24 of 24. The output is coherent text.

**Prefill** (`generate`, Llama 3.1 8B BF16, spark-5, CUDA 13.0.3, 2026-11-26, the GPU otherwise idle; chunks of 2048
tokens, mean of 3 after a warm-up, from an empty cache to the first token):

| Prompt | Time to first token | Prefill rate |
|---|---|---|
| 20 tokens | 93.9 ms | 213 tok/s |
| 128 tokens | 99.8 ms | 1,283 tok/s |
| 2048 tokens | 490.5 ms | 4,176 tok/s |
| 8192 tokens | 2,122.9 ms | 3,859 tok/s |

Before prefill, `generate` ran the prompt as decode steps at about 65 ms per token (about 133 s for 2048 tokens). A short
prompt costs about one pass over the 15 GB of weights. The prefill's logits match the CPU reference on the real weights
(8.5e-3), and so do the next three steps'.

`attn_prefill` (`verify --bench`, 32 heads, 8 KV heads, `head_dim` 128, with its `v_nonfinite` pass): 68.4–68.9
TFLOP/s for a 2048-token prompt and 79.6–80.3 TFLOP/s at 8192, within 3.68e-3 of f64 causal attention (scaled by the output's largest value, since P is
rounded to bf16 for the P·V product). The NaN guard (harden-decode-prefill-runtime) costs about 2%: `main`
without it measured 70.0–71.0 and 81.6–82.0 in runs alternated with it on spark-5 (2026-11-28), and the time to first
token is unchanged. Checking every V fragment in the product loop cost 25%, and scanning every tile in the kernel 10%. Tile sweep at 2048 / 8192 tokens (TFLOP/s),
measured before the guard:

| Query rows × keys, stages | 2048 | 8192 |
|---|---|---|
| 128 × 64, 2 (planned) | 69.4 | 80.3 |
| 192 × 64, 2 | 67.3 | 85.3 |
| 192 × 32, 2 | 65.8 | 81.6 |
| 64 × 32, 2 | 65.5 | 73.9 |
| 128 × 32, 2 | 64.2 | 75.8 |
| 128 × 32, 3 | 61.9 | 72.5 |
| 64 × 64, 2 | 50.9 | 55.6 |
| 64 × 32, 3 | 41.9 | 45.0 |

**QSA indexer** (`verify configs/qwen3.8-flash-next-nvfp4.json --bench`, spark-5, CUDA 13.0, 2026-11-28, with a vLLM
engine resident; keys rotated through copies that don't fit in L2, as decode reads them from DRAM). Prep and every
selection match the CPU reference: at positions 0–7 and 262,136–262,143 the compressed keys bitwise and the queries
within one bf16 rounding (error 0 here; 4.9e-3 in an earlier run on other data, where f32 and f64 normalization round a
value differently), with a group whose keys cancel (1, 2^-24, -1, 0) pooling to exactly 0. The selection is exact at every
context, including a tie at the top and a three-way tie at the cutoff that only one slot is left for, both placed by the
GPU's own scores of the keys. The counter must be 0 after every launch and after the timed ones, and the repeat and
timed launches write over a sentinel. Caches of 1, 2 and 3 groups pass too.

| Context | Groups | `qsa_index_select` µs | Key scan |
|---|---|---|---|
| 1 | 0 | 4.1 | – |
| 5 | 1 | 6.2 | – |
| 2,051 | 512 | 12.7 | 128 KB |
| 32,768 | 8,192 | 35.9 | 2 MB |
| 262,144 | 65,536 | 122.5 | 16.8 MB |

`qsa_index_prep` takes 6.2 µs. At 262K the launch moves the keys at about 137 GB/s overall. Its threshold search almost
always catches K candidates in one gather pass (seeds 1, 3 and 7 time 124.6–131.6 µs); a miss costs one more pass, as
seed 5's 161.2 µs shows. (`--seed` is used as `seed | 1`, so seeds 2 and 3 are the same run.)
The first version (an 8-bit radix select straight over the scores) took 172.5 µs with the keys in L2.

**MoE decode layer** (`verify --bench`, spark-5, CUDA 13.0, 2026-11-28, with a vLLM engine resident). The router's
ids equal the reference ranking of its logits exactly, with ties planted at the top-k boundary, under both
normalizations; every later stage matches an f64 reference computed from the GPU's previous stage.

| Model | Router | Whole layer (router included) | Launches | Worst stage error |
|---|---|---|---|---|
| Qwen3-30B-A3B (BF16, 128 experts, top-8) | 7.7 µs | 322.2 µs, 236 GB/s | 3 | 2.7e-3 |
| Qwen3.8 Flash Next (512 experts, top-10, NVFP4 + MXFP8 shared) | 16.4 µs | 161.5 µs, 219 GB/s | 7 | 3.1e-3 |

Qwen3-30B-A3B's decode estimate at 32K goes from 42.99 ms (23.3 tok/s, router GEMV plus a launch per expert, isolated
kernel times without launch gaps) to 40.64 ms (24.6 tok/s, the measured layer); the planner ceiling is 25.3.

**Grouped NVFP4 prefill, Flash Next routed experts** (`verify --bench --moe-routes`, spark-5, GB10, driver 580.178.04,
CUDA 13.0.88, 2026-12-29, with a vLLM engine resident and serving nothing; medians of 3 runs of SHA-1455's kernels,
probes:runs/2026-12-30-SHA-1455-tail-pair*-change; the 2,048-token row is the median of 2 runs of its prototype at the same shape,
in an earlier session that read 2–4% faster, probes:runs/2026-12-29-SHA-1455-r6-zs5 and -r7-zs5). Layer 47's routes replayed from a real 14,568-token prompt (the
16K chunk repeats its first 1,816 tokens), random experts with the checkpoint's scale spread, launches rotated over
copies of the touched experts so the weights come from DRAM. The floor is the touched experts' bytes at the measured
262.6 GB/s; TFLOP/s counts routed rows only, against the measured 498 peak.

| tokens | BM | `quant_fp4_rows` µs | `gate_up` µs (TFLOP/s) | `down` µs (TFLOP/s) | layer ms | floor ms (experts) | worst error |
|---|---|---|---|---|---|---|---|
| 2,048 | 64 | 163 | 3,725 (36) | 2,038 (33) | 5.83 | 3.99 (379) | 4.46e-3 |
| 4,096 | 64 | 123 | 4,585 (59) | 2,750 (49) | 7.41 | 4.29 (407) | 2.83e-3 |
| 16,384 | 128 | 494 | 8,051 (133) | 8,177 (66) | 16.81 | 4.59 (436) | 5.19e-3 |

vLLM's b12x kernel takes 36.8 ms a layer for the 14,568 tokens on this GB10 (lab REPORT §13.11); at 16,384 tokens the
grouped kernels take 16.81 ms. Before SHA-1455 they took 8.05 ms at 4,096 tokens and 17.46 at 16,384 in the same session (`main` at `777fcc3`). The worst error is the BF16 accumulator's: `verify` holds the atomic
`down` to its own adds' rounding bound around the ordered output, and the ordered output to 1/64 of the f64 reference. The quantizer is bitwise
equal to the host's, `gate_up`'s intermediate is exact up to its half code step, and the ordered combine repeats
bitwise. Every kernel has 0 bytes of spill and local memory at BM 64 and 128.

**What a fixed order costs** (SHA-1477, `1f3d365`, same command and routes, medians of 3 runs, probes:runs/2026-12-31-SHA-1477-down-1 to -3). The
ordered time is `gemm_moe_down_fp4_ordered` and `moe_prefill_combine` together:

| tokens | atomic `down` µs | ordered µs | extra per layer |
|---|---|---|---|
| 4,096 | 2,503 | 6,095 | 3.59 ms |
| 16,384 | 7,833 | 21,129 | 13.30 ms |

Over 48 layers like this one that is 0.64 s, and a whole cold 16K prompt took 0.64 s longer with `generate --repeatable` (SHA-1546, [performance.md](performance.md) section 1). It writes
each routed row as f32 and reads it back, 1.68 GB each way per layer at 16K; at 262.6 GB/s that traffic alone takes 12.8 ms.

**Prefill GEMMs** (`verify --bench`, spark-5, CUDA 13.0, 2026-11-26, with a vLLM engine resident and idle; M = 2048):

| Llama 3.1 8B | Tile | TFLOP/s | cuBLAS (PyTorch 2.13) |
|---|---|---|---|
| `gemm_qkv_proj` 2048x6144x4096 | 128x256x32, 3 stages | 73.7–74.4 | 100.8 |
| `gemm_o_proj` 2048x4096x4096 | 128x256x32, 3 stages | 66.3–69.5 | 89.4 |
| `gemm_gate_up_proj` 2048x28672x4096 | 128x256x32, 3 stages | 75.0–75.1 | 81.3 |
| `gemm_down_proj` 2048x4096x14336 | 128x256x32, 3 stages | 65.6–66.0 | 94.1 |

Every GEMM is within 3.82e-3 of an f64 reference, at M = 2048 and at a ragged 2011. The GEMMs of a 2048-token prompt take
about 403 ms (about 5,080 tok/s); with attention, the isolated kernel times sum to about 417 ms (norms, RoPE and
activations not included). Walking M down each weight tile
(the activations fit in L2) measured 66–75 TFLOP/s, L2 groups of N tiles 64–72, and a plain N-major order 20–50.

| NVFP4 GEMV (spark-5, CUDA 13.0, 2026-11-25) | Bytes per launch | Max error | µs | GB/s |
|---|---|---|---|---|
| Flash Next `gemv_expert_gate_up` (10 experts) | 18.4 MB | 3.7e-3 | 83.4 | 220-221 |
| Flash Next `gemv_expert_down` (10 experts) | 9.2 MB | 3.8e-3 | 44.1 | 209-210 |
| Qwen3-30B-A3B `gemv_expert_gate_up` (8 experts) | 14.2 MB | 3.7e-3 | 58.9 | 240-241 |
| Qwen3-30B-A3B `gemv_expert_down` (8 experts) | 7.1 MB | 3.8e-3 | 30.4 | 231-233 |

  Expert GEMVs are timed so that no expert is reread within 3x the L2; random expert draws from one table read
  up to 10% faster from L2 reuse. With 20 or 40 experts per launch the gate/up GEMV reads 228-234 GB/s, so about
  3% of the 10-expert time is per-launch cost: the GPU-side drain and ramp at each kernel boundary, which a
  CUDA graph does not remove (220-223 GB/s captured) and PDL should overlap. The Llama 3.1 8B BF16 `gemv_lm_head` measured 242-246 GB/s.
  Qwen3-30B-A3B in NVFP4 sums to 39.4 tok/s (ceiling 43.5), with its BF16 `lm_head` 2.6 ms of the 25 ms.

| MXFP8 GEMV, Flash Next (spark-5, CUDA 13.0, 2026-11-28) | Weight + scale bytes | Max error | µs | GB/s |
|---|---|---|---|---|
| `gemv_gdn_in_proj` (16,480 x 2560, fused q/k/v, z, a, b, with the conv1d epilogue) | 43.5 MB | 3.8e-3 | 172-178 | 245-253 |
| `gemv_qsa_in_proj` (13,952 x 2560, fused q, k, v, indexer) | 36.8 MB | 3.8e-3 | 149 | 246-247 |
| `gemv_gdn_out_proj`, `gemv_qsa_o_proj` (2560 x 6144) | 16.2 MB | 3.7e-3 | 69 | 234-236 |
| `gemv_shared_gate_up` (1280 x 2560) | 3.4 MB | 3.7e-3 | 15.6 | 215-217 |
| `gemv_shared_down` (2560 x 640) | 1.7 MB | 3.6e-3 | 9.2 | 183-184 |

| HyperConnection, Flash Next (spark-5, CUDA 13.0, 2026-11-28) | Weight bytes | Max error | µs | GB/s |
|---|---|---|---|---|
| `gemv_hc_down_inject` (324 x 10,240, with combine + norm) | 6.6 MB | 5.1e-3 | 30.9 | 215 |
| `gemv_hc_down_final` (320 x 10,240) | 6.6 MB | 3.6e-3 | 31.1-31.4 | 209-211 |
| `gemv_hc_up` (10,240 x 320, with SiLU + gated mean) | 6.6 MB | 3.8e-3 | 28.6-28.9 | 227-229 |
| `hc_mixer` (down then up, back to back) | 13.2 MB | - | 60.8-62.3 | 212-217 |

  A mixer's budget is 1.15 x 13.2 MB / 245 GB/s = 61.9 µs: across runs the mixer measured 60.8-62.3 µs, on days when
  the Llama BF16 `gemv_lm_head` read 236-239 GB/s rather than 245. The 97 mixers per token cost about 6 ms. The down kernel
  pays about 4-5 µs of fill and drain at its launch boundaries (6.6 MB per launch); PDL is the planned fix.

| Gated DeltaNet recurrence, Flash Next (spark-5, CUDA 13.0, 2026-11-29) | State bytes read + written | Max error | µs | GB/s |
|---|---|---|---|---|
| `gdn_recurrence` (48 heads x 128 x 128 FP32, with L2 norms, gates and gated norm; 62 registers, no spills) | 6.3 MB | 8.6e-3 over 1,000 steps | 27.7-27.8 | 226-227 |

  The recurrence's bar is 35 µs per layer; the 36 GDN layers spend about 1.0 ms of a token in it. Over 1,000 steps the
  FP32 state drifts from the f64 reference by 1.1e-6 of its largest value. The output error is BF16 rounding of `o`
  where the f32 and f64 values straddle a rounding boundary (bounded near 1.2e-2, under the 1/64 tolerance). `verify` also
  runs nine single steps from crafted inputs, each into a second slot and then in place: 2^126 under a strong decay (the
  kernel decays before reducing), a large term the update cancels next to a small one it keeps (the output is reduced
  from the updated state, as the fork does), 2^80, whose outputs' squares pass FP32 (the norm's sum of squares is
  rescaled by powers of two), a 2^64 q and a 2^64 k (the L2 norms are rescaled the same way), and four gates: A_log =
  128 with a = -128, where `exp(A_log)` overflows and softplus underflows; a = dt_bias = 2^127, whose sum is past FP32;
  a = -2^100 with dt_bias = -1 and A_log = 2^100, where the rounded sum drops the -1 that decides the decay; and
  a = -inf with A_log = 128 and a unit key, where exp(g) is 1 (softplus 0; the fork's product is inf x 0 = NaN there,
  though it gives 1 for a finite exp(A_log)) and the update still runs, instead of the NaN of an unguarded two-sum. Each second slot starts as a NaN sentinel and each output as BF16 NaN, so an element the
  kernel does not store fails the check rather than passing as a stored 0. The fork squares q, k and o in FP32 and forms the gate as a product of a rounded sum, so it returns zero for the 2^80 and
  2^64 q cases and a NaN state for A_log = 128.

  MXFP8 timing rotates at least 8 weight copies, with scale bytes in the real range: with 2 copies of a 43.5 MB matrix
  (what 3x the L2 gives) part of it stayed in L2 and read 270-280 GB/s, and all-zero scale bytes timed only the rare
  tiny-scale path. The Llama 3.1 8B BF16 `gemv_lm_head` read 238 GB/s in the same session, so
  GB10 bandwidth that day was a few percent below the 242-251 GB/s measured on earlier days.
