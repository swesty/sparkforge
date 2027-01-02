<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# Playbook: DFlash2 block drafter (Flash Next)

Last checked: 2027-01-02 (no new search of published work). Updated to sparkforge `HEAD` (`7b36968`) with the SHA-914 final end-to-end numbers at `28d236a` (2027-01-02) and SHA-1545 (PR #265, merged at `fe97d17`, review follow-ups in SHA-1613). Historical "In `generate`" rows are from `ba47f7f`, `21ee622`, `8804dac` and `5227b5e`; the drafter kernels are from `7fc8566` plus SHA-1483's guards and SHA-1545's selector confidence output; published work looked up 2026-12-28, from 2025-01-01. Labels and source names are defined in [../README.md](../README.md); hardware numbers are in
[../gb10.md](../gb10.md).

**Scope:** the kernels that turn the target's hidden states and one token into a block of drafts, for
`incoai/Qwen3.8-Flash-Next-DFlash2` (`dflash_*` and `gemm_dflash_*`). The drafter has five layers and reads the target
after layers 5, 15, 25, 35 and 45. A block of 1 + k rows (2 to 8) runs once per round and gives k drafts. The block's
rows see each other in both directions, so this is not a causal decode step. `generate --drafter`
runs it (SHA-884), choosing 2, 4, 6 or 7 drafts each round from selector confidence by default (`--drafts auto`, SHA-1545, PR #265; code: `src/speculation.rs`). The verify pass that follows it is in [gemv-m2-5.md](gemv-m2-5.md).

## The limit

With the target's 4-bit draft head (`--draft-head`, 357.6 MB) a draft pass reads 1,362 MB of weights plus 42 MB of window
keys and values: 5.3 ms at 262.6 GB/s (code: the plan's byte count, printed by `verify --drafter`). With the 12-bit
`lm_head` (955.5 MB) it reads 1,960 + 42 MB, 7.6 ms. The other big readers are `gate_up` (5 × 78.6 MB), `qkv`, `down`, `fc` and the packed context K/V matrix. Attention's window is 2% of
the bytes.

## Current best on GB10

Whole pass as one PDL-chained graph of 82 launches: context for the round's rows, the block, the 4-bit `lm_head` and the
selector. Means of 15 rounds (measured: probes:runs/2026-12-29-SHA-884-pass-pairs-4, spark-5, CUDA 13.0, 2,048-position window).

| block rows | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| ms | 5.83 | 5.85 | 5.88 | 5.94 | 6.14 | 6.35 | 6.34 |
| GB/s | 241 | 240 | 238 | 236 | 229 | 221 | 221 |

Three `--bench` runs of the same build read 5.97 to 6.04 ms at 5 rows and 6.32 to 6.34 at 8, and an earlier build with the same
speed (see "Tried") 5.89 and 6.29, so runs differ by about 0.1 ms (measured: probes:runs/2026-12-29-SHA-884-drafter-plain-inputs-bench-{1,2,3},
`…-drafter-pr-bench`). A run the next day, with two one-comparison guards added, read 6.28 and 6.58: the large weight reads it
did not change were slower too, the 4-bit head by 6% and `gate_up` by 4%, so compare builds only in alternating runs (measured:
probes:runs/2026-12-30-SHA-884-drafter-review-1-bench).

With the 12-bit head and the first shapes it took 8.33 to 9.36 ms (measured: probes:runs/2026-12-29-SHA-884-drafter-bench-3ctas).

Kernels alone, µs a launch, medians of those three runs. Use them to see where the bytes go,
not to choose shapes (see "How to measure"):

| kernel | launches a pass | 5 rows | GB/s | 8 rows | GB/s |
|---|---|---|---|---|---|
| `gemv_lm_head_draft_m4` / `_m7` | 1 | 1,478.7 | 242 | 1,573.1 | 227 |
| `dflash_gemv_gate_up` | 5 | 321.6 | 245 | 338.5 | 232 |
| `dflash_gemv_fc` (input in tiles from 4 rows) | 1 | 275.0 | 238 | 283.0 | 232 |
| `dflash_gemv_ctx_kv` | 1 | 218.2 | 240 | 222.3 | 236 |
| `dflash_gemv_down` (input in tiles from 7 rows) | 5 | 165.9 | 237 | 184.2 | 213 |
| `dflash_gemv_qkv` | 5 | 135.9 | 231 | 142.8 | 220 |
| `dflash_gemv_o_proj` (input in tiles from 7 rows) | 5 | 91.3 | 230 | 102.7 | 204 |
| `dflash_attn` (tensor cores from 7 rows) + `dflash_attn_merge` | 5 + 5 | 52.8 + 4.1 | 159 | 75.0 + 4.1 | 112 |
| `dflash_gemv_conv_deltas` | 10 | 20.2 | 162 | 27.5 | 119 |
| `dflash_topk` + `_merge` + `dflash_select` | 1 each | 12.3 + 6.1 + 8.2 | – | 17.8 + 6.1 + 12.3 | – |

The prompt's last 2,048 positions go through `gemm_dflash_fc` (2.23 ms), `gemm_dflash_ctx_kv` (1.59 ms) and the norm,
rotary and append kernels (0.46 ms), 4.3 ms summed over kernels timed alone (measured, same runs). Their five taps take
0.22 ms each before that, and 4 µs each for a round's rows.

After SHA-1545 (PR #265) added per-draft confidence writes to `dflash_select`, `verify --drafter --bench` read 5.91 ms
at 5 rows and 6.22 ms at 8 rows (with `dflash_select` at 10.2 and 14.5 µs), within the ~0.1 ms run-to-run spread
(measured: probes:runs/2026-12-31-SHA-1545-drafter-bench, spark-5, CUDA 13.0.88, `gpu_shared: no`, `cpu_shared: no`).

## In `generate`

### Final end-to-end numbers (SHA-914, 2027-01-02)

Measured on spark-5 at sparkforge `28d236a` (`--drafter`, `--drafts auto` default, 8-row blocks, 4-bit draft head,
resident PLE table in GPU memory, greedy, checkpoint page cache dropped before each process; every cited sparkforge run
reads `gpu_shared: no` and `cpu_shared: no`; measured: probes:SHA-914-final-bench/results-28d236a.md,
probes:SHA-914-final-bench/README.md, probes:runs/2027-01-02-SHA-914-final-*). vLLM is timed over HTTP (7 drafts, fp8 KV
cache, cold `cache_salt`) and sparkforge in process.

- **8 fleet A/B prompts (384 tokens):** **70.02 tok/s** mean across all 8 of 8 prompts (range 46.5 to 94.5 tok/s),
  **3.462 tokens a round** (acceptance by position 0.779 / 0.559 / 0.653 / 0.508 / 0.702 / 0.575 / 0.654; positions 3 to
  7 are verified only on rounds where `--drafts auto` picks a higher count), against vLLM's **60.91 tok/s** (7 drafts,
  3.598 tokens a round, 2026-12-18; **1.15×**).
- **6 real 4K and 16K tasks (384 tokens):** **68.94 tok/s** mean against vLLM's **60.82 tok/s** (2027-01-01), **1.13×**
  overall and ahead on every task by **1.05× to 1.37×**:

| task, 384 tokens | sparkforge, tok/s | vLLM, median (range) | ratio | tokens a round (sf, vLLM) | ms a round (sf, vLLM) |
|---|---|---|---|---|---|
| code, 4K | 72.6 | 57.1 (55.1 to 63.9) | 1.27× | 4.352, 4.112 | 60.0, 70.4 |
| arithmetic, 4K | 97.3 | 91.6 (87.8 to 93.0) | 1.06× | 6.279, 6.634 | 64.5, 72.1 |
| prose, 4K | 44.0 | 36.6 (35.8 to 37.9) | 1.20× | 2.253, 2.577 | 51.2, 69.9 |
| code, 16K | 56.8 | 53.7 (49.3 to 61.1) | 1.06× | 3.114, 3.801 | 54.9, 70.5 |
| arithmetic, 16K | 95.2 | 91.1 (86.4 to 96.3) | 1.05× | 6.177, 6.662 | 64.9, 72.5 |
| prose, 16K | 47.8 | 34.9 (33.6 to 39.4) | 1.37× | 2.471, 2.528 | 51.6, 70.3 |
| **mean of the six** | **68.94** | **60.82** | **1.13×** | | |

  Rounds are 10 to 27% shorter than vLLM's (51.2 to 64.9 ms against 69.9 to 72.5), mostly because `--drafts auto`
  verifies 2, 4, 6 or 7 drafts where vLLM always verifies 7; at the same 7 drafts sparkforge's round averaged 67.9 ms
  against vLLM's 70.9 ms (about 4% shorter, at `5227b5e`; measured: probes:SHA-914-final-bench/README.md).
- **Cold time to first token (`--drafter`, resident PLE table in GPU memory):** **0.85 / 2.52 / 5.01 / 21.00 s** (847 /
  2,515 / 5,006 / 20,998 ms) at **4K / 16K / 32K / 128K**, against vLLM DFlash2's **1.62 / 5.43 / 10.58 / 47.79 s**
  (1,624 / 5,429 / 10,577 / 47,785 ms) — 1.9× to 2.3× faster (measured: probes:runs/2027-01-02-SHA-914-final-dflash-4k-t1,
  `-16k-t1`, `-32k-t1`, `-128k-t2`, all `gpu_shared: no` and `cpu_shared: no`). SHA-1621 (PR #270, merged at `7b36968`)
  subsequently skipped stream stores on non-tapped attention mixers during prefill; layers tapped by the drafter still
  store streams by row (code: `src/engine/block_drafter.rs`, `src/engine/chunk.rs`).
- **128K unified memory:** DFlash2 fits in GB10's unified memory at 128K context with the resident PLE table loaded
  (measured: probes:SHA-914-final-bench/README.md, probes:runs/2027-01-02-SHA-914-final-dflash-128k-t2).
- **Do not cite repeated-passage speculative speeds** for either engine: answers end after 30 to 45 tokens and
  subsequent repetition or looping dominates draft acceptance (measured: probes:SHA-914-final-bench/results-28d236a.md).

### Historical fixed-count sweep and per-round selection (`SHA-884`, `SHA-1545`)

A round is the draft pass, a verify pass of k + 1 rows, accept, the state select and the taps for the next block. Greedy, 384 tokens on each of the fleet's 8
A/B prompts, tok/s averaged over prompts, the rest pooled (measured: probes:SHA-884-generate/logs, spark-5, sparkforge `ba47f7f`; 6 drafts from
`logs-2`, `21ee622`):

| drafts, block rows | 3, 8 | 4, 5 | 4, 8 | 5, 8 | 6, 8 | 7, 8 |
|---|---|---|---|---|---|---|
| tok/s | 59.07 | 62.17 | 62.38 | **63.78** | 63.36 | 61.74 |
| ms a round | 49.98 | 53.26 | 53.61 | 57.29 | 61.43 | 65.11 |
| tokens a round | 2.834 | 3.070 | 3.108 | 3.305 | 3.435 | 3.490 |

- **5 drafts of the trained 8-row block are the best fixed count.** One more draft costs 3.6 to 4.1 ms a round.
- **The count to use depends on the text.** Code and arithmetic do best with 5 to 7 drafts, prose and chat with 3. The best count for each
  prompt after the fact gives 66.6 tok/s (measured, same logs).
- **The drafter's own scores say which drafts will be accepted.** Confidence q is the softmax share of a draft's selector score among its 16 candidates. An
  accepted draft has more of it than a refused one in 91.8% of pairs, and sigmoid(-0.53 + 0.71 logit q) is within 0.03 of the accepted share in every
  group of 12,679 drafts (measured: probes:SHA-1545-draft-scores/README.md, spark-5, the 8 prompts, greedy).
- **Choosing 2, 4, 6 or 7 drafts from those scores each round (`--drafts auto`, SHA-1545, PR #265, merged at `fe97d17`) is the default** on 8-row blocks (code: `src/speculation.rs`, `CountRule`, `AUTO_DRAFTS = [2, 4, 6, 7]`, `AUTO_ROUND_MS = [46.8, 54.0, 61.7, 65.6]`; remaining PR #265 review follow-ups are tracked in **SHA-1613**). Each per-count graph ends by drafting the next round's 7 tokens and confidences, and the host picks the count maximizing `E(k) - rate * T(k)` using `p = sigmoid(-0.5 + 0.7 c)` and a table-time running rate so runs repeat (code: `src/speculation.rs`, `src/engine/block_drafter.rs`). In SHA-1545's A/B series it was **7.8% faster than a fixed 5** on the six short prompts with an undisturbed pair of runs (74.45 against 69.08 tok/s; the two chat prompts had `cpu_shared: yes` and no clean pair there, later covered cleanly by the 8-of-8 70.02 tok/s SHA-914 series above), and 10.3% on six long ones (69.69 against 63.19; the best fixed count there, 6, gives 64.05). On the long ones the fixed counts ran through auto's graphs, 7 drafts made and a host read every round, which `--drafts 5` does not pay. It is faster on each of the twelve, and the output is plain decode's (measured: probes:SHA-1545-draft-scores/README.md, probes:runs/2027-01-01-SHA-1545-gen-*, spark-5, sparkforge `5227b5e`, 2027-01-01). The replay of recorded scores had predicted 8.4% (68.9–69.2 tok/s). In the same kind of replay a rule on recent acceptance gains 1.5% (64.72 tok/s), and knowing every round's count beforehand 20.8% (**77.07 tok/s**). Offline replay to close the remaining ~70 → 77 tok/s gap is tracked in **SHA-1636** (see "Open questions").
- **Running rounds one by one, which this needs, adds 0.07 ms a round to batches** (measured: probes:SHA-1545-draft-scores/logs/rounds-long.log, 7 drafts both ways). It is the
  host's read after each round and one more drafted block a run. About 0.06 ms is the block (unverified inference: 6 blocks of 6.22 ms over 621 rounds), so the read's own cost is not known, only that it is small.
- **The output is plain decode's.** All 14 prompts at 5 and 7 drafts, up to 16,000 tokens, and the 8 short ones at the other shapes (measured, same logs).
- **The drafter accepts what it does in vLLM.** With 7 drafts and the full `lm_head` for them, as in vLLM, the 8 prompts take 869 rounds, inside the 826 to 876 of vLLM's
  four passes (measured: probes:SHA-884-generate/logs-2, probes:SHA-884-dflash2-acceptance runs 4 and 6). Compare whole passes: vLLM's text changes from pass to
  pass, and one prompt's rounds with it by up to 24.
- **The 4-bit draft head keeps 1% fewer tokens a round and is faster:** 878 rounds at 65.3 ms against 869 at 67.8 (measured: probes:SHA-884-generate/logs-2).
- **Judge a change to the rounds from one prompt state.** Two runs with the prompt in chunks do not start from the same bits, and 5 of 6 long prompts gave
  other text in `generate` than in the comparison (measured: probes:runs/2026-12-31-SHA-884-gen-*).

## What the measurements say

- **The pass is `lm_head` and dense GEMVs.** At 5 rows it is 0.6 ms above its byte floor (measured). Attention accounts
  for about 0.12 ms of that: (56.9 − 32) µs × 5 (unverified inference from the two measured times).
- **Attention waits on memory, not on tensor-core work.** With two blocks per SM, 17–19% of warp slots were occupied and
  the largest stall was the long scoreboard, 32% (measured: probes:runs/2026-12-29-SHA-884-drafter-attn-ncu; that run
  has `cpu_shared: yes`, so use its shares, not its times).
- **Choosing the draft count is a question about the verify pass:** a draft pass takes 6 of a round's 57 ms. An estimate made before the rounds ran, from isolated
  verify kernels plus 2 ms a row, put the best fixed count at 4 drafts and 55.1 tok/s
  (unverified model: probes:SHA-884-dflash2-acceptance/category_model.py). Measured, the best fixed count is 5 and 63.8 tok/s; choosing 2, 4, 6 or 7 drafts per round from selector confidence (`--drafts auto`, SHA-1545) reaches **70.02 tok/s** on the same 8 prompts (measured: probes:SHA-914-final-bench/results-28d236a.md), leaving ~7 tok/s below the 77.07 tok/s oracle-count replay bound (unverified gap across sessions; SHA-1636).

## Rounding, and what "matches vLLM" can mean

Compared with vLLM's own functions on the real checkpoint, 16 recorded blocks and 88 drafts (measured:
probes:SHA-884-dflash2-reference/README.md).

- **The last layer amplifies rounding.** Changing only the precision of vLLM's sums from FP32 to FP64 moves a layer's
  output by up to 0.044 of the row's largest value from the same input, and by 0.129 when the block runs through. It
  also changes a draft in 5 of the 16 blocks.
- **sparkforge is as close as that.** Each layer alone is within 0.054 and the run-through block within 0.122. From the
  recorded inputs all 88 drafts are equal. Run through, 10 of the 88 change, in 4 of the 16 blocks (measured:
  probes:runs/2026-12-30-SHA-884-drafter-review-1-recorded).
- **`torch.topk` has no tie rule.** Two tokens with equal logits at the 16th place can swap, and the selector can then
  choose the other one. sparkforge keeps the lower id.
- **Rounding points that matter to copy** (code: `src/drafter/codegen.rs`, design D11 of `add-dflash2-drafter`): cosine
  and sine go to FP32 and then BF16 before the rotation; the convolution rounds each coefficient, product and sum.

## Tried, and what happened

| change | result | How known |
|---|---|---|
| A third attention block per SM (33,024 B each, 8 heads × 18 splits instead of 12), to raise the 19% occupancy | no gain. At 5 rows attention went from 57.2 + 9.7 to 60.8 + 4.1 µs, at 8 rows from 95.7 to 86.6; the whole pass stayed within +0.5% and −1.3%. Kept: it needs less shared memory and no shared weight table | measured: probes:runs/2026-12-28-SHA-884-drafter-bench against `…-drafter-bench-3ctas` |
| Two weight rows a warp (a grid of 160 blocks) for the three matrices with 2,560 output rows, `fc`, `o_proj` and `down`. `plan_gemv` gives them one (320 blocks) | adopted. Not a matter of residency: staged whole, `down` at 5 rows takes 76,800 B and fits one block an SM (code: the plan). The likely cause is twice the weight bytes in flight a lane (unverified). Against one row a warp, both staged, the whole pass is 156 ± 11 µs faster at 4 rows, 286 ± 11 at 5 and 550 ± 15 at 8. At 2 rows it is 50 ± 8 µs slower, kept because a 2-row block gives one draft | measured: probes:runs/2026-12-29-SHA-884-pass-pairs-2 |
| Those three with the input read through L1 and L2 instead of staged | not adopted. Alone it was the fastest form from 4 rows (`fc` 329 → 284 µs at 5 rows, `down` 195 → 165, against one row a warp), but staging makes the whole pass 235 ± 10 µs faster at 5 rows and 369 ± 28 at 8. The plan stages whole rows to 6 rows and tiles from 7 (tiles against whole: +46 ± 6 µs at 5, −71 ± 10 at 7, −50 ± 9 at 8); `fc` only fits whole to 3 | measured: probes:runs/2026-12-29-SHA-884-gemv-shapes, probes:runs/2026-12-29-SHA-884-pass-pairs-2 |
| The input read directly for the other matrices, grid unchanged | not adopted. Alone, `ctx_kv` is 4 to 11% faster and `conv_deltas` 8 to 22% at every block size, but the whole pass is slower: +48 ± 5 µs at 5 rows, +241 ± 23 at 7, +229 ± 25 at 8 (16 alternating pairs). The cause is not known. `qkv` and `gate_up` gain nothing reliable even alone | measured: probes:runs/2026-12-29-SHA-884-gemv-shapes-2, probes:runs/2026-12-29-SHA-884-pass-pairs |
| 4 or 16 warps a block, or one row a warp, for those four | no shape beats the plan at every block size on `qkv` or `gate_up`; 16 warps are up to 29% slower at 8 rows | measured: same run |
| Staging the input in tiles for the other matrices | at 7 and 8 rows whole rows are faster: `conv_deltas` 27.9 against 40.3 µs at 8, `ctx_kv` 222.5 against 236.4, `qkv` 140.3 against 148.3, `gate_up` 319.2 against 331.8. The plan stages whole rows, or none | measured: probes:runs/2026-12-29-SHA-884-gemv-shapes |
| Attention's scores and weighted sums on the tensor cores (`mma.sync m16n8k16`), same tiles, masks and splits, 133 registers and still three blocks per SM | adopted from 7 rows. At 8 the whole pass is 137 ± 25 and 142 ± 21 µs faster in two runs; at 7, 72 ± 23 in one and 13 ± 10 in the other. No gain below (+14 ± 12 and +3 ± 9 at 5). Alone, µs a layer at 2 / 5 / 7 / 8 rows: 59.4 / 64.6 / 69.9 / 75.7 against 49.5 / 53.8 / 69.4 / 86.4 on CUDA cores: it starts about 10 µs higher and grows less with rows | measured: probes:runs/2026-12-29-SHA-884-pass-pairs-2, `…-pass-pairs-3`, `…-drafter-attn-pair` |
| One packed K/V matrix for the five layers' context instead of five GEMVs | adopted from vLLM, 218.2 µs at 5 rows; five separate GEMVs were not timed | measured: probes:runs/2026-12-29-SHA-884-drafter-plain-inputs-bench-2; code |
| Inputs written by the pass as `const T* __restrict__` | removed; only weights keep it. nvcc 13.0 moved one load above the PDL wait (`*start` in `dflash_attn_m2`, which no kernel of the pass writes); NVRTC moved none in the same source. With plain pointers neither moves any, and the pass is no slower: +11 ± 7 µs at 5 rows and +5 ± 9 at 8 with `__restrict__` put back | measured: probes:SHA-884-pass-order/README.md, probes:runs/2026-12-29-SHA-884-pass-pairs-4 |
| A block of 8 rows instead of 5, at 4 drafts | level: 62.38 against 62.17 tok/s. It keeps 1.2% more tokens a round and the round takes 0.35 ms longer. The default is 8 rows, as trained | measured: probes:SHA-884-generate/logs |
| Guards on what the kernels read from device memory: no table row for an anchor outside the vocabulary, no attention at a position the model lacks, and values hidden from a row left out instead of multiplied by 0 | adopted, no measurable cost. The kernels before them were 38 ± 10 µs a pass faster at 6 rows at most, where the same source compiled again was 34 ± 18 faster; at the other sizes 20 ± 15 at most. Attention takes 101 to 150 registers instead of 96 to 146, still three blocks per SM and no spills | measured: probes:runs/2026-12-30-SHA-1483-pass-pairs-2 |
| Per-round draft count selection from selector confidences (`--drafts auto`, 2 / 4 / 6 / 7 drafts, one captured graph per count ending with the next round's 7 drafts; SHA-1545, PR #265) | adopted as default (review follow-ups in SHA-1613). +7.8% over fixed 5 on 6 clean short prompts (74.45 vs 69.08 tok/s), +10.3% on 6 long prompts vs fixed 5 through auto's graphs (69.69 vs 63.19); 70.02 tok/s on all 8 A/B prompts and 68.94 tok/s on 6 real 4K/16K tasks at `28d236a`, same output ids as plain decode. One-by-one rounds add 0.07 ms a round to batches (mostly one extra drafted block a run) | measured: probes:SHA-1545-draft-scores/README.md, probes:runs/2027-01-01-SHA-1545-gen-*, probes:SHA-914-final-bench/results-28d236a.md, probes:runs/2027-01-02-SHA-914-final-* |

## Published, not yet tried on GB10

| technique | source, license, date | reported result | what it would test here |
|---|---|---|---|
| `dflash_attn.cu`: 128 blocks of 56 KB, keys and values staged once for all query rows, flash-decoding merge. `dflash_attn` takes its structure from it | vLLM `0.1.dev21553+gab86b7073`, Apache-2.0, read 2026-12-28 in the lane's container | 13 µs a layer in its docstring, which names SM120 and no device, so not a GB10 number | 56 KB fits once per SM here, so its grid needs three waves on 48 SMs |
| DFlash2 block, convolution and selector | inco.ai/blog/dflash2 (2026-08-18); github.com/z-lab/dflash (MIT); vLLM PR #52816; all read 2026-12-28 | not quoted: no GB10 numbers | neither says whether a block shorter than the trained 8 rows is supported |
| Flash Next with DFlash2 on one DGX Spark | NVIDIA developer forum thread 387384, read 2026-12-28 | about 57 tok/s, whole engine | our vLLM runs give 60.11 (measured: probes:SHA-884-dflash2-acceptance/README.md, run 7), 60.91 on the 8 A/B prompts, and 60.82 on 6 real 4K/16K tasks; sparkforge reaches 70.02 and 68.94 at `28d236a` (measured: probes:SHA-914-final-bench/results-28d236a.md) |

## Open questions

- **Why do direct reads slow an overlapped pass?** Every drafter GEMV tried is slower with them in the graph, though most are
  faster alone. Decision experiment: Nsight Systems node traces of the two passes at 7 rows, to see which nodes lengthen.
- **Does the target's verify pass gain from the same shape? Answered (SHA-1432, PR #235, merged).** Its 2,560-row MXFP8
  projections (`gemv_gdn_out_proj`, `gemv_qsa_o_proj`) gained from a 64-output-row CTA (16 warps × 4 rows) with tiled x
  staging (512 columns), not two rows a warp: isolated at M = 8, `gemv_gdn_out_proj` fell from 101.3 to 76.8 µs and
  `gemv_qsa_o_proj` from 104.5 to 76.6 µs (211–212 GB/s, 89% of M = 1), and in the chained 48-layer pass `gdn_out_proj`
  saved 1.06 ms at M = 5 (measured: probes:SHA-1432-verify-width/; full results in [gemv-m2-5.md](gemv-m2-5.md)).
- **How much of the 70 → 77 tok/s gap can offline-vetted drafting and verify changes close? (SHA-1636)** `--drafts auto`
  measures 70.02 tok/s on the 8 A/B prompts (`28d236a`), against the 77.07 tok/s oracle-count replay bound
  (probes:SHA-1545-draft-scores/README.md; unverified cross-session gap). Decision experiments (offline replay on
  recorded draft scores before changing engine or kernel code, tracked in **SHA-1636**; PR #265 review follow-ups are
  tracked separately in **SHA-1613**):
  1. **Calibrated confidence rule:** test whether richer calibration beats the two-parameter `sigmoid(-0.5 + 0.7 c)`
     rule (`code: src/speculation.rs`).
  2. **Top-2 tree verify replay:** simulate branching on the selector's top-2 candidates at low-confidence draft
     positions to check whether extra accepted tokens outweigh the added verify rows.
  3. **M = 8 count-share audit for SHA-1313:** measure how often `--drafts auto` picks 7 drafts (M = 8 verify rows);
     SHA-1313's tensor-core MXFP8 verify GEMVs saved 1.10 ± 0.09 ms on `gdn_out_proj` and 0.38 ± 0.09 ms on
     `gdn_in_proj` in the chained pass at M = 8, but not at M = 6 (measured: probes:SHA-1313-mxfp8-tc-gemv/README.md;
     see [gemv-m2-5.md](gemv-m2-5.md)), so reopening SHA-1313 depends on the M = 8 share.

## How to measure

- **Choose a kernel's shape on the whole pass, both versions alternating in one process.** Timed alone, a shape can win and
  still slow the overlapped graph (see "Tried"; method in probes:SHA-884-pass-pairs/README.md).
- **Do not trust a pass difference under about 60 µs.** The same kernels compiled twice differed by up to 60 ± 12 µs a pass, which
  the standard error of the pairs does not show (measured: probes:runs/2026-12-29-SHA-884-pass-pairs-4). Tiles against whole rows
  (46 to 71 µs) and the tensor cores at 7 rows (13 to 72) are therefore not settled; the other choices are well above it.
- **Hide a value by leaving it out, not with a weight of 0.** NaN times 0 is NaN. Only the first rows - 1 positions of the window
  are hidden from some rows and seen by others, so both attention kernels add those in a loop of their own (code: `ATTN` and
  `ATTN_MMA` in `src/drafter/codegen.rs`). With the weights of 0 put back, `verify --drafter` fails at every block size
  (measured: probes:runs/2026-12-30-SHA-1483-mutant-zero-weights).
- **`verify --drafter` also runs each round overlapped and compares every buffer with the same launches one at a time.** A kernel
  made to read its input before waiting failed only that check, at all seven block sizes (measured:
  probes:runs/2026-12-29-SHA-884-mutant-early-read).
- Kernels and pass: `verify configs/qwen3.8-flash-next-nvfp4.json --drafter configs/qwen3.8-flash-next-dflash2.json
  --bench`, beside the vLLM lane, through `spark-gpu.sh timing`.
- Real checkpoint: `verify-weights <target> --drafter <dir> --recording <dir>`, with the recording from
  probes:SHA-884-dflash2-reference.
- A pass run back to back reads each weight once in about 1.4 GB of traffic, so nothing stays in L2. Kernels timed alone
  rotate copies of their weights (code: `times` in `src/verify/drafter.rs`).
- End-to-end speculative decode: use the 6 real 4K/16K tasks (`SHA-884-generate/long.json`) or the 8 fleet A/B prompts
  (e.g. probes:SHA-914-final-bench/run-final.sh), never the repeated-passage prompts (where answers stop after 30 to 45
  tokens and loops distort acceptance), and cite only spark-5 runs whose `env.txt` records `gpu_shared: no` and
  `cpu_shared: no`.
