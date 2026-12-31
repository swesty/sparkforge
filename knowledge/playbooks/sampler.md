<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# Playbook: decode sampler (greedy argmax and Gumbel-max temperature)

MTP rows added 2026-12-29 from SHA-775's runs (sparkforge `410a89b` and `510ed78`; no new search of published work).
Last checked: 2026-12-27 (sparkforge `8f9d730`, the SHA-775 planning check; no sampler kernel changed since `bcc88bb`;
published work looked up for 2026-12-02 to 2026-12-27, with older Flash Next MTP reports on GB10 not recorded before).
Before that 2026-12-02 (sparkforge `bcc88bb`, Linear SHA-774, SHA-962 and SHA-775; published work looked up the same
day). Labels and source names are defined in [../README.md](../README.md); hardware numbers are in
[../gb10.md](../gb10.md).

**Scope:** the last kernels of a decode step, which turn the `lm_head` logits into the next token, write it to the
output and advance the device-side position so one captured graph replays every step. Greedy decode uses
`argmax_advance`; positive temperature uses the pair `sample_temperature_partials` + `sample_temperature_advance`
(Gumbel-max over the full vocabulary with Philox random numbers). Flash Next's vocabulary is 248,320 BF16 logits
(0.50 MB); Llama 3.1 8B uses the same `argmax_advance` over 128,256. The `lm_head` GEMV that feeds them is in
[gemv-m1.md](gemv-m1.md). How MTP changes the sampler is at the end of this page.

## The limit

The sampler reads 2 bytes per vocabulary entry, 496,640 B on Flash Next. At 262.6 GB/s that is 1.9 µs, so by bytes the
sampler is a rounding error (unverified arithmetic). What bounds it is latency: a reduction over 248,320 values to one
winner, one launch (greedy) or two dependent launches (temperature), and, for temperature, a Philox4x32-10 call per 4
tokens, two `logf` per token and an FP64 compare per candidate (code: `TEMPERATURE_SAMPLER` in `src/codegen.rs`).
Which of those dominates is not measured (see open questions).

At M = 1 the sampler is 0.06% of the step: `argmax_advance` took 0.021 ms of a 34.32 ms GPU span at position 4096
(measured: probes:SHA-916-decode-byte-budget/budget-sha915-4096.md). It is serial, though: it is the step's last
stage, after `lm_head` (code: `Stage::Head` in `src/engine/binding.rs`), and the next step's embedding gather reads
its token.

## Current best on GB10

| kernel | what it does per step | time | How known |
|---|---|---|---|
| `argmax_advance` (greedy), one CTA of 1,024 threads | argmax of 248,320 BF16 logits, write token and output slot, position + 1 | 20.6 µs per launch in the decode graph at position 4096 (about 24 GB/s) | measured: probes:runs/2026-12-01-SHA-915-nsys-node-4096 with probes:SHA-916-decode-byte-budget/budget-sha915-4096.md (sparkforge `b5efc54`). `verify` checks it but does not time it (code: `token_kernels` in `src/verify.rs`) |
| `sample_temperature_partials` (48 CTAs × 256 threads) + `sample_temperature_advance` (1 CTA × 256) | Gumbel-max sample at temperature T, write token and output slot, position + 1, RNG offset + 1 | 22.6 µs for the pair, `verify --bench`, temperature 0.8, about 22 GB/s by its 2-bytes-per-logit count | measured: probes:runs/2026-12-02-SHA-774-verify-rebased-main (spark-5, CUDA 13.0, sparkforge `3df79d4`); 22.7 µs in probes:runs/2026-12-02-SHA-774-verify-sampler-device-sentinel (`073aa9e` plus one uncommitted file); `docs/kernels.md` Part 1 |

The two rows are not comparable: the greedy number is in the graph, right after `lm_head` wrote the logits; the
temperature number is back-to-back launches over one 0.50 MB logits buffer that `verify --bench` writes once (code:
`temperature_sampler` in `src/verify.rs`), so its logits probably sit in L2 (unverified). Neither kernel has been timed
the other way.

End to end, greedy and temperature 0.8 (seed 42) decoded at 27.36 and 27.21 tok/s on a 103-token smoke prompt, 32
tokens each (measured: probes:SHA-774-flash-next-runtime/sparkforge-generate/temperature-smoke.log, sparkforge `d73117e`). One short run per arm does not separate a 0.2 ms
difference per token from run-to-run noise (unverified).

The sampler kernels merged with the Flash Next runtime in PR #68 (`675dad5`, 2026-12-02; SHA-962 comment and
`docs/performance.md` §5). `docs/kernels.md` Part 1 still lists them as "SHA-774 (branch)".

## What the code does

- **Greedy** (code: `ARGMAX` in `src/codegen.rs`): each of 1,024 threads strides over the vocabulary keeping its best
  (value, index); a warp shuffle tree and a shared-memory pass reduce to one. Ties go to the lowest index, NaN never
  wins (so `-inf` can), and all-NaN logits give token 0. Thread 0 writes `*token`, `out[*pos]` and increments `*pos`.
  `verify` checks ties, NaN placement and the all-`-inf` and all-NaN cases (code: `token_kernels` in `src/verify.rs`).
- **Temperature** (code: `TEMPERATURE_SAMPLER` in `src/codegen.rs`): the sample is argmax over tokens of
  logit + T × Gumbel noise, which draws from softmax(logits / T) without computing a probability. Philox4x32-10 keyed
  by the request seed gives 4 random words per counter; the counter is (group of 4 token ids, 0, generated-token
  index), so each token's noise depends only on its id and the step, not on the grid (code). Each word keeps 23 bits,
  mapped to the midpoint of its bucket in (0, 1), then −log(−log u). Candidates are compared by differences in FP64,
  (logit_a − logit_b) + T × (noise_a − noise_b), so extreme finite logits do not overflow and equal large logits keep
  their noise (code comment); infinities are ordered first. The partials kernel runs
  min(ceil(vocab / 1,024), 48 SMs) = 48 CTAs (code: `sampler_blocks` in `generate`, `src/codegen.rs`); the advance
  kernel reduces the 48 partials in one CTA, then writes the token and advances position and RNG offset.
- **Prompt replays draw nothing:** both kernels skip sampling while `pos < sample_start`, so forced prompt tokens leave
  the RNG offset unchanged (code). `generate` captures either the greedy or the sampling graph, chosen by
  `--temperature` > 0; the seed is printed for replay (code: `src/main.rs`).
- **The check:** `verify` replays the same Philox words in a scalar f64 host reference and requires the exact token ids
  over 8 samples for random logits, equal near-maximum logits at a tiny temperature, all NaN, all `-inf`, and a mix
  with two `+inf` (code: `temperature_sampler`, `temperature_reference` in `src/verify.rs`).
- **Not implemented:** top-k, top-p, min-p, repetition penalties, log-probabilities, and any kernel that computes a
  softmax normaliser (code: none in `src/`). SHA-774's plan listed a top-k/top-p fallback; it was not built.

## Tried, and what happened

| change | result | How known |
|---|---|---|
| Greedy argmax on the GPU that also records the token and advances the position, so one captured graph replays every step with no host round trip | adopted; the dense Llama model decodes at its planner ceiling (15.5 / 15.0 / 12.1 tok/s at 1K / 4K / 32K) | code: `ARGMAX`; measured: PR #26, `docs/kernels.md` Part 4 |
| Full-vocabulary Philox4x32-10 Gumbel-max inside the graph, RNG advanced on the device once per generated token | 22.6 µs for the pair; matches the scalar CPU reference over 248,320 tokens; on a synthetic checkpoint the same seed reproduces output and changing only the seed's upper 32 bits changes it | measured: probes:runs/2026-12-02-SHA-774-verify-rebased-main (22.6 µs); code: the seed test in `tests/load_plan.rs` |
| Sampler sentinel built in device code (`__device__ empty()`) instead of a namespace-scope constexpr aggregate, which nvcc rejected (codex-review cycle 3) | 22.7 µs against 22.6 µs before, within run-to-run variation | code comment in `TEMPERATURE_SAMPLER`; measured: the two SHA-774 verify runs above |

## Published, not yet tried on GB10

Looked up 2026-12-02 from the pages and source named; numbers are the authors'. No published sampler measurement on
GB10 was found in that lookup.

| technique | source, license, date | reported result | what it would test here |
|---|---|---|---|
| Sorting-free top-k, top-p and min-p sampling: rejection sampling with a rising pivot, and dual-pivot rejection sampling that at least halves the search range each rejected round, all in one kernel | FlashInfer blog "Sorting-Free GPU Kernels for LLM Sampling" (Xing, Ye, Hou, Ceze, Chen), 2025-03-10; FlashInfer is Apache-2.0 | vLLM on 1 × H100: total sampling time down by more than 50% on the three models tested | How to add top-k / top-p without a vocabulary sort, if SHA-774's planned fallback is built |
| `flashinfer.sampling`: `sampling_from_logits`, `softmax` with temperature, `log_probs`, `top_k_top_p_sampling_from_logits`, `top_k_mask_logits`, and `chain_speculative_sampling` (a fused kernel for chain speculative sampling, after Chen et al. 2023) | FlashInfer documentation, version 0.7.6, read 2026-12-02 | no numbers on that page | `chain_speculative_sampling` is the operation MTP verify needs at temperature > 0: accept or reject each draft against target and draft probabilities, then sample the correction |
| vLLM's `flashinfer_sample`: FlashInfer's top-k, top-p or combined kernels, used only on CUDA with more than 16 SMs, a supported compute capability and `VLLM_USE_FLASHINFER_SAMPLER` not 0; FlashInfer does not expose post-filter log-probabilities | vLLM `vllm/v1/sample/ops/topk_topp_sampler.py` on `main`, Apache-2.0, read 2026-12-02 | – | GB10's 48 SMs pass the SM gate; whether vLLM treats compute capability 12.1 as supported was not checked |
| AIR top-k (iteration-fused radix select) and GridSelect | Zhang, Naruse, Li, Wang (NVIDIA), "Parallel Top-K Algorithms on GPU: A Comprehensive Study and New Methods", SC23 (November 2023) | not quoted: the paper's pages refused automated fetches on 2026-12-02 | Top-k over 248,320 logits. sparkforge already has an exact radix select for the QSA indexer: a threshold search over 256 sorted samples, then an 8-bit radix select in shared memory (code: `qsa_index_select`; `docs/kernels.md` Part 2, PR #32) |
| Per-row best value, its lowest id and the row's log-sum-exp in one kernel (`fn_row_best`, one 1,024-thread CTA per row, two passes over the row); a split form over 32 one-warp CTAs per row with an atomic last-arrival fold that keeps the same bits (`fn_row_best_max`, `fn_row_best_sum`); a per-row top-K by two 8-bit histogram passes over a BF16 order key, then a column-ordered scatter (`fn_row_topk`) | TensorFold `202e7e26a` (github.com/ashhart/TensorFold, Apache-2.0), `zig/kernels/cuda/flashnext_mtp.cu`; split added in commit `b75d16653`, 2026-11-21 | No timing published. The commit says one 1,024-thread CTA per row "fills one SM" on a one-row draft step, which is why the split exists | The MTP shape: max, id and log-sum-exp for M = 5 verify rows in one launch; and the same single-CTA limit as our `argmax_advance` |
| Block verification: verify the draft block jointly rather than token by token; accepts more drafts at temperature > 0 and leaves greedy output unchanged | Sun et al., via the basetenlabs/deepseek-ultrafast study (Elastic License 2.0, ideas only), SHA-775 comment, 2026-11-20 | – | An option for MTP at temperature > 0 |
| Sampler tests against an f64 host reference that replays the same Philox numbers, plus chi-square distribution tests | same SHA-775 comment | – | sparkforge does the first; it has no distribution test, so a flaw shared by kernel and reference (SHA-962) passes |
| Draft `lm_head` over a 16,000-token shortlist of the 248,320 vocabulary, Flash Next MTP on one GB10 | [Kris Bailey, "Shortlist MTP Mostly Worked Around a Bad Kernel Choice"](https://huggingface.co/blog/krisbailey/shortlist-mtp-mostly-worked-around-a-bad-kernel-ch), 2026-09-05, read 2026-12-27; no code or license | One GB10, temperature 0, 256 tokens, engine not named: full vocabulary 26.6 (MTP2) and 25.2 (MTP3) tok/s, shortlist 27.6 and 27.7, after a low-M GEMM fix for SM121 that alone gave about 6.9%. The author's verdict: most of the shortlist's earlier gain came from the slow full-vocabulary kernel, not the shortlist | A draft-head cut (SHA-781) is worth what the full-vocabulary draft `lm_head` costs against the rest of the round. Ours is the 12-bit M = 1 GEMV at 3.8–4.2 ms (gemv-m1.md), already near its byte floor, 15–20% of a modelled round here (see gemv-m2-5.md, "Which k?") |
| Adaptive MTP with 4 draft slots and a 47,149-token draft vocabulary, Flash Next on two Sparks | [ai-muninn, DGX Spark part 49](https://ai-muninn.com/en/blog/qwen38-flash-next-two-sparks-checkpoint), 2026-09-28, read 2026-12-27; no license stated | TP = 2 with expert parallel, not one GB10: 51.9 → 72.0 tok/s median; accepted tokens per step 3.154 on code, 1.226 on English and 0.114 on Chinese with the list (0.978 after adding 5,606 ids); "one MTP step takes 51 ms" | A truncated draft vocabulary fails on text outside the list; a shortlist needs a per-language check before it counts |
| Built-in MTP k = 2 on one Spark, vLLM with a PLE mmap patch | [classmethod, "DGX Spark single node: Flash Next vs GLM 3-bit vs 27B"](https://dev.classmethod.jp/en/articles/dgx-spark-single-node-flash-next-vs-glm-3bit-vs-27b/), 2026-09-06, read 2026-12-27 | One GB10, RadixArk NVFP4, C = 1, greedy, 256 tokens: 28.01 tok/s with MTP k = 2 against 17.51 without; no acceptance reported | Another engine on one GB10 chose k = 2; its plain decode is far below ours (31.6), so only the ratio carries over |
| Throughput-aware verification length: the GPU picks how many drafts to verify from draft-side acceptance estimates and the measured target latency; block-parallel GDN verify kernels that store no state per token and rebuild every GDN layer's accepted state in one launch | [HybridSpec, arXiv 2611.04055](https://arxiv.org/abs/2611.04055) (Wang, Zhang, Liu, Li), 2026-11-02, CC BY 4.0, read 2026-12-27 (abstract only); no code link | GPU not stated in the abstract: 1.75–1.88× over autoregressive decoding at one request, greedy; GDN kernels 1.54–4.04× over default at lengths 4–16 | Choosing k from measured verify cost and acceptance, which is the question gemv-m2-5.md "Which k?" asks; the GDN half is the log-and-fold family in [gdn-recurrence.md](gdn-recurrence.md) |

## Open questions

- **Where do 20.6 µs (greedy) and 22.6 µs (temperature) go, against a 1.9 µs byte floor?** `argmax_advance` runs one
  CTA, so one SM reads the whole vocabulary (unverified inference: it is limited by one SM's load latency). The
  temperature pair spreads over 48 CTAs but adds Philox, two `logf` per token, an FP64 compare per candidate and a
  second launch, and lands in the same range (unverified: 20.6 µs is a graph time and 22.6 µs a `verify --bench`
  time, which are not directly comparable). Decision experiment: Nsight Compute on `verify`'s
  launches of all three kernels (as root, see [../gb10.md](../gb10.md#measuring-on-gb10)), and a 48-CTA greedy argmax
  with a last-CTA merge timed in the graph. At M = 1 the prize is at most about 20 µs per step (0.06%); it grows with
  MTP (below).
- **Fold the sampler into `lm_head`?** The design lists F11, `lm_head` + sampling, as a planned fusion
  (`openspec/changes/add-inference-engine/design.md`, decision 7). Inference (unverified): `lm_head`'s CTAs could keep
  per-CTA best candidates, the last CTA to finish picks the token, and the logits write and re-read and one launch
  boundary go away. Decision experiment: build it on the greedy path and compare the 4K step in a same-session trace.
- **Reach the low-probability tail (SHA-962).** With 23 random bits per token the Gumbel noise spans only about 19.45
  (from −2.81 to 16.64), so a token 20 or more logits behind the leader, at the sampling temperature, can never be
  sampled for any seed; the `verify` reference uses the same bucket formula and cannot catch it (SHA-962, from two
  codex-review cycles of PR #68). The same ticket rejects temperatures that round to zero in `f32` (`--temperature
  1e-50` becomes greedy and ignores `--seed`). Decision experiment (SHA-962): draw more random bits per token, test with
  controlled random words that a token 20 logits behind wins for some word, compare tail mass against analytic softmax
  with an independent check, and time the pair in `verify --bench` before and after; more Philox words per token cost
  more Philox calls (unverified).

## How MTP changes the sampler

MTP speculative decoding (SHA-775, in progress since 2026-12-27) drafts k = 4 tokens with the MTP layer and verifies them in one
M = 5 pass. Per speculative step the sampler then runs:

- **once per draft, at M = 1**, on the main `lm_head`'s logits, since the MTP layer has none (SHA-775). Four drafts
  plus the verify pass put five sampler runs on the critical path of each step; at today's 20.6 µs per greedy argmax
  that is about 0.1 ms (unverified arithmetic), small against vLLM's measured 63.5–65.1 ms per MTP step on spark-5
  (measured: probes:SHA-774-flash-next-runtime/README.md §2).
- **once over the 5 verify rows.** Greedy needs each row's argmax, compared with the next draft, accepting the longest
  matching prefix plus one bonus token. Greedy output must be identical with MTP on and off (SHA-775 done-when;
  design.md decision 8), which holds only if each verify row's logits are bitwise those of an M = 1 step (see
  [gemv-m2-5.md](gemv-m2-5.md#design-constraints-already-decided)) and the tie rule is the same, lowest id first, as
  `argmax_advance` already uses (code).
- **Temperature needs probabilities.** Rejection sampling (Chen et al. 2023, the algorithm behind FlashInfer's
  `chain_speculative_sampling`) accepts draft x with probability min(1, p(x) / q(x)), where p is the target and q the
  draft distribution at that position, and on rejection samples from the normalised max(0, p − q). That needs each
  verify row's maximum and log-sum-exp, the draft rows' too, and one uniform draw per position (published method;
  application here unverified). The current sampler never computes a probability (code), so it cannot serve verify
  at temperature > 0 as written. The design requires sampling to stay distribution-preserving (design.md, goals).
- **Which rows, how many CTAs.** One 1,024-thread CTA per row would give 5 CTAs for verify, about the time of one row
  if rows run in parallel on separate SMs (unverified); TensorFold split its per-row best over 32 CTAs per row because
  a single row filled only one SM (published, above).
- **Acceptance sets the payoff.** gb10-kernel-lab measured 82% acceptance on live traffic (92%, 86%, 79%, 72% by draft
  position, about 4.3 tokens per step) and 47–58% on the A/B prompt (measured in vLLM: lab:REPORT.md §5).
- **Acceptance length by k on the fleet suite** (SHA-884 `bench.py`: eight prompts, two each of code, math, prose and
  chat; 384 tokens; temperature 0, thinking off). vLLM's MTP k = 4 on spark-5 accepted 0.778, 0.567, 0.398 and 0.287 of
  drafts at positions 0–3 (accepted over drafted, so each already includes the earlier positions' rejections), for an
  acceptance length (tokens per verify step) of 3.03 and 51.60 tok/s; k = 3 gave 2.74–2.76 and 50.99–51.08 tok/s
  (measured in vLLM: probes:SHA-884-dflash2-acceptance/README.md, runs 1 and 3, 2026-12-18). Summing the positions gives
  1.78, 2.35, 2.74 and 3.03 for k = 1..4 (unverified: it assumes a shorter chain accepts its first positions at the same
  rates; the k = 3 sum matches the k = 3 measurement).
- **sparkforge's own acceptance at k = 4, same 8 prompts, 384 tokens, temperature 0.** 0.761, 0.562, 0.409 and 0.281
  by draft position, 3.004 tokens emitted per round over 1,020 rounds, with token-by-token prompt ingest (measured:
  probes:runs/2026-12-29-SHA-775-tbt-mtp4-p0 to -p7, sparkforge `510ed78`, spark-5). With the default chunked ingest:
  0.793, 0.584, 0.401, 0.290 and 3.061 per round (measured: probes:runs/2026-12-28-SHA-775-mtp4-p0 to -p7, `410a89b`).
  Both are within 0.02 per position of vLLM's numbers above, so the drafts' kernels and formats cost no measurable
  acceptance on this suite. Scored with the 4-bit copy of `lm_head`, the drafts do as well: 0.762, 0.563, 0.404 and 0.281, 3.010 a round, against
  0.758, 0.559, 0.408 and 0.279, 3.004 a round, with the full head in the same session (measured: probes:runs/2026-12-30-SHA-1484-tbt-on-p0
  to -p7 and -tbt-off-p0 to -p7, sparkforge `55547ff`).
- **Greedy parity holds, given an ingest that repeats.** With `--token-by-token`, plain decode, `--mtp 4` and
  `--mtp 4 --mtp-index-share off` emit identical ids on all 8 prompts (measured: the tbt runs above, plus
  `tbt-plain-p*` and `tbt-mtp4-noshare-p*`), and `--temperature 0.7 --seed 7` twice gives identical ids
  (`tbt-t07-seed7-a`/`-b`). Chunked ingest does not repeat bit for bit: its MoE down adds expert outputs with bf16x2
  atomics (code: `Combine::Atomic`, `src/engine/chunk.rs`), so at a near-tie the first token flips between runs with
  or without MTP (measured: plain prompt 4 gave 36, 760, 36, 760 over four runs, `p4-first-plain-1..4`; `--mtp 4`
  gave 760, 760, 36, 760). A parity check must therefore use token-by-token ingest.
- **The sampler's share of a round.** In the round trace, `argmax_rows` (5 launches a round) and `accept_greedy` took
  0.31 and 0.04 ms of a 73.3 ms round, 0.5% together (measured share, PDL overlap removed: probes:SHA-775-mtp/
  round-shares.txt from runs/2026-12-28-SHA-775-round-nsys; that run says `cpu_shared: yes` from nsys itself, so the
  shares are for planning). The sampler is not where an MTP round's time goes; the four draft `lm_head` reads were, 22%
  of the round (10% on the 4-bit copy, SHA-1484).

Decision experiment for the MTP sampler (SHA-775): a 5-row kernel returning max, lowest id and log-sum-exp per row,
timed in `verify --bench` against `argmax_advance` at M = 1 in the same session; done when it costs no more than one
`argmax_advance` and its greedy ids match `argmax_advance` on each row bitwise.

**Built and timed (SHA-775, 2026-12-29)**, cold-L2 medians in isolation (measured: probes:runs/2026-12-29-SHA-775-mtp-kernels-bench-3 (sparkforge `7851da7`, spark-5, CUDA 13.0.88, `gpu_shared: no`, `cpu_shared: no`, 0 failing rows)):

| kernel | what it does | µs |
|---|---|---|
| `argmax_rows` | best value and lowest id of each of 5 rows, ties, NaN and infinities as `argmax_advance` | 20.6 |
| `sample_rows_partials` | Gumbel-max partials of 5 rows at temperature, with each row's softmax sum for acceptance | 332.6 |
| `accept_greedy` | longest matching prefix plus the target's token, writes the round's tokens and count | 4.1 |
| `accept_sampled` | rejection sampling per position, then the residual or bonus draw | 17.7 |

`argmax_rows` costs what one `argmax_advance` row did (20.6 µs, above), so the decision experiment's bar is met.
The sampled path is about 0.35 ms a round, under 0.5% of a 73 ms round; at temperature 0 the sampler is 0.5% of
the round in the graph (above).

## Measuring the sampler on GB10

1. `verify <config> --bench` times the temperature pair as one row (`sample_temperature`) and checks greedy without
   timing it. Note that its logits buffer is reused across launches.
2. For the in-graph time, a node-level `PROFILE=nsys` trace of `generate` and `byte_budget.py`, which lists the
   sampler under "kernels with no planner bytes". Run greedy and temperature separately: the graph holds one or the
   other. A full-model run stops the spark-5 Flash Next lane (`:8112`); ask the user before every stop.
3. Any change to the random-number path must keep `verify`'s exact-id check against the replayed Philox reference,
   and SHA-962 adds an independent distribution check.
