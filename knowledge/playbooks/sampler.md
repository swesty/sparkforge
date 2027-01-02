<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# Playbook: decode sampler (greedy argmax and Gumbel-max temperature)

Last checked: 2027-01-02 (no new search of published work), at sparkforge `7b36968` (reconciled merged speculation
milestones SHA-775, SHA-1484, SHA-884, SHA-1545 and SHA-914 final runs; cross-linked SHA-1636, SHA-962 and SHA-1587).
Before that: 2026-12-29 (MTP rows added from SHA-775's runs, sparkforge `410a89b` and `510ed78`); 2026-12-27
(sparkforge `8f9d730`, the SHA-775 planning check; no plain sampler kernel changed since `bcc88bb`; published work
looked up for 2026-12-02 to 2026-12-27, with older Flash Next MTP reports on GB10 not recorded before); 2026-12-02
(sparkforge `bcc88bb`, Linear SHA-774, SHA-962 and SHA-775; published work looked up the same day). Labels and source
names are defined in [../README.md](../README.md); hardware numbers are in [../gb10.md](../gb10.md).

**Scope:** the last kernels of a decode step, which turn the `lm_head` logits into the next token, write it to the
output and advance the device-side position so one captured graph replays every step. Greedy decode uses
`argmax_advance`; positive temperature uses the pair `sample_temperature_partials` + `sample_temperature_advance`
(Gumbel-max over the full vocabulary with Philox random numbers). Flash Next's vocabulary is 248,320 BF16 logits
(0.50 MB); Llama 3.1 8B uses the same `argmax_advance` over 128,256. The `lm_head` GEMV that feeds them is in
[gemv-m1.md](gemv-m1.md). How speculative decoding (MTP, DFlash2 and `--drafts auto`) uses `argmax_rows`,
`sample_rows_partials`, `accept_greedy[_d<k>]` and `accept_sampled[_d<k>]` is at the end of this page.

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
| `sample_temperature_partials` (48 CTAs × 256 threads) + `sample_temperature_advance` (1 CTA × 256) | Gumbel-max sample at temperature T, write token and output slot, position + 1, RNG offset + 1 | 22.6 µs for the pair, `verify --bench`, temperature 0.8, about 22 GB/s by its 2-bytes-per-logit count (22.8 µs at `5c22683`) | measured: probes:runs/2026-12-02-SHA-774-verify-rebased-main (spark-5, CUDA 13.0, sparkforge `3df79d4`); 22.7 µs in probes:runs/2026-12-02-SHA-774-verify-sampler-device-sentinel (`073aa9e` plus one uncommitted file); 22.8 µs in probes:runs/2026-12-31-SHA-1545-counts-bench (`5c22683`, `gpu_shared: no`, `cpu_shared: no`); `docs/kernels.md` Part 1 |
| `argmax_rows`, `sample_rows_partials`, `accept_greedy`, `accept_sampled` (5 verify rows, M = k + 1) | per-row greedy argmax or Gumbel-max partials + softmax sums, then device-side prefix or rejection accept | 20.6, 332.6, 4.1 and 17.7 µs (isolated, cold-L2 medians) | measured: probes:runs/2026-12-29-SHA-775-mtp-kernels-bench-3 (spark-5, CUDA 13.0.88, sparkforge `7851da7`, `gpu_shared: no`, `cpu_shared: no`); details below |

The two rows are not comparable: the greedy number is in the graph, right after `lm_head` wrote the logits; the
temperature number is back-to-back launches over one 0.50 MB logits buffer that `verify --bench` writes once (code:
`temperature_sampler` in `src/verify.rs`), so its logits probably sit in L2 (unverified). Neither kernel has been timed
the other way.

End to end, greedy and temperature 0.8 (seed 42) decoded at 27.36 and 27.21 tok/s on a 103-token smoke prompt, 32
tokens each (measured: probes:SHA-774-flash-next-runtime/sparkforge-generate/temperature-smoke.log, sparkforge `d73117e`). One short run per arm does not separate a 0.2 ms
difference per token from run-to-run noise (unverified).

The plain sampler kernels merged with the Flash Next runtime in PR #68 (`675dad5`, 2026-12-02; SHA-962 comment and
`docs/performance.md` §5; `docs/kernels.md` Part 1 still lists them as "SHA-774 (branch)"). The speculative verify
and accept kernels merged with MTP in SHA-775 (PRs #227–#229, 2026-12-30), and per-count accept variants
(`accept_greedy_d<k>`, `accept_sampled_d<k>`) merged with `--drafts auto` in SHA-1545 (PR #265, 2027-01-01).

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
  with two `+inf` (code: `temperature_sampler`, `temperature_reference` in `src/verify.rs`). On the speculative path,
  `verify` also runs a 10⁶-round chi-squared distribution check on `accept_sampled` (code: `src/verify/accept.rs`).
- **Not implemented:** top-k, top-p, min-p, repetition penalties, log-probabilities, probabilistic drafts (`q` not
  one-hot) for speculative sampling, and a softmax normaliser on the M = 1 path (code: none in `src/`; speculative
  `sample_rows_partials` does compute each verify row's online max and `exp(z/T - max)` sum for one-hot rejection
  sampling). SHA-774's plan listed a top-k/top-p fallback; it was not built.

## Tried, and what happened

| change | result | How known |
|---|---|---|
| Greedy argmax on the GPU that also records the token and advances the position, so one captured graph replays every step with no host round trip | adopted; the dense Llama model decodes at its planner ceiling (15.5 / 15.0 / 12.1 tok/s at 1K / 4K / 32K) | code: `ARGMAX`; measured: PR #26, `docs/kernels.md` Part 4 |
| Full-vocabulary Philox4x32-10 Gumbel-max inside the graph, RNG advanced on the device once per generated token | 22.6 µs for the pair; matches the scalar CPU reference over 248,320 tokens; on a synthetic checkpoint the same seed reproduces output and changing only the seed's upper 32 bits changes it | measured: probes:runs/2026-12-02-SHA-774-verify-rebased-main (22.6 µs); code: the seed test in `tests/load_plan.rs` |
| Sampler sentinel built in device code (`__device__ empty()`) instead of a namespace-scope constexpr aggregate, which nvcc rejected (codex-review cycle 3) | 22.7 µs against 22.6 µs before, within run-to-run variation | code comment in `TEMPERATURE_SAMPLER`; measured: the two SHA-774 verify runs above |
| Speculative verify-row argmax, sampled partials and device-side accept (`argmax_rows`, `sample_rows_partials`, `accept_greedy`, `accept_sampled`; SHA-775, PRs #227–#229) | adopted. 5-row `argmax_rows` takes 20.6 µs (same as 1-row `argmax_advance`), `accept_greedy` 4.1 µs, `sample_rows_partials` 332.6 µs, `accept_sampled` 17.7 µs. Greedy output matches plain decode bit for bit on all 8 A/B prompts (`--token-by-token`); `accept_sampled` passes a 10⁶-round chi-squared test (p = 0.807) | code: `VERIFY_ROWS`, `ACCEPT` in `src/codegen.rs`, `src/verify/accept.rs`; measured: probes:runs/2026-12-29-SHA-775-mtp-kernels-bench-3 (`7851da7`, `gpu_shared: no`, `cpu_shared: no`), probes:SHA-775-mtp/README.md |
| 4-bit NVFP4 copy of `lm_head` for drafts (`gemv_lm_head_draft`, `--mtp-draft-head`, on by default; SHA-781 PR #223, SHA-1484 PR #241) | adopted; full `lm_head` still verifies every token, so greedy output is unchanged. 1,452–1,485 µs alone vs 3,759–3,839 µs for the 12-bit head. On MTP k = 4, cut 10.4–10.5 ms/round on the three prompts where both arms were unshared (draft heads dropped from 22% to 10% of the round) at unchanged acceptance (3.010 vs 3.004 tokens/round). On DFlash2 (7 drafts), 878 vs 869 rounds at 65.3 vs 67.8 ms/round (61.6 vs 60.2 tok/s) | code: `src/speculation.rs`; measured: probes:runs/2026-12-29-SHA-781-draft-head-bench, probes:runs/2026-12-31-SHA-1545-counts-bench, probes:SHA-1484-mtp-draft-head, probes:SHA-884-generate/logs-2 (`21ee622`, `gpu_shared: no`, `cpu_shared: no`) |
| DFlash2 block drafter (`generate --drafter`, SHA-884 PR #258) and per-round dynamic draft count (`--drafts auto`, SHA-1545 PR #265) | adopted as the DFlash2 default for 8-row blocks. Each round picks k ∈ {2, 4, 6, 7} from the 7 selector confidences (`CountRule` in `src/speculation.rs`) and dispatches to a captured graph with per-count accept kernels (`accept_greedy_d<k>`, `accept_sampled_d<k>`). +7.8% over fixed 5 on 6 unshared short A/B prompts (74.45 vs 69.08 tok/s); final `SHA-914` series at `28d236a` reaches **70.02 tok/s** on all 8 A/B prompts and **68.94 tok/s** on 6 real 4K/16K tasks (1.15× and 1.13× vLLM DFlash2), matching plain decode on all 14 prompts | code: `CountRule` in `src/speculation.rs`, `round_kernels` in `src/codegen.rs`; measured: probes:SHA-1545-draft-scores/README.md (`5227b5e`), probes:SHA-914-final-bench/results-28d236a.md (`28d236a`, `gpu_shared: no`, `cpu_shared: no`) |

## Published, not yet tried on GB10

Looked up 2026-12-02 from the pages and source named; numbers are the authors'. No published sampler measurement on
GB10 was found in that lookup.

| technique | source, license, date | reported result | what it would test here |
|---|---|---|---|
| Sorting-free top-k, top-p and min-p sampling: rejection sampling with a rising pivot, and dual-pivot rejection sampling that at least halves the search range each rejected round, all in one kernel | FlashInfer blog "Sorting-Free GPU Kernels for LLM Sampling" (Xing, Ye, Hou, Ceze, Chen), 2025-03-10; FlashInfer is Apache-2.0 | vLLM on 1 × H100: total sampling time down by more than 50% on the three models tested | How to add top-k / top-p without a vocabulary sort, if SHA-774's planned fallback is built |
| `flashinfer.sampling`: `sampling_from_logits`, `softmax` with temperature, `log_probs`, `top_k_top_p_sampling_from_logits`, `top_k_mask_logits`, and `chain_speculative_sampling` (a fused kernel for chain speculative sampling, after Chen et al. 2023) | FlashInfer documentation, version 0.7.6, read 2026-12-02 | no numbers on that page | Greedy-draft rejection sampling (`q` one-hot) is now built (`sample_rows_partials` + `accept_sampled`, SHA-775). What `chain_speculative_sampling` would still test here is probabilistic drafts (`q` not one-hot, sampling from normalised max(0, p − q)), which SHA-775 left out as a non-goal |
| vLLM's `flashinfer_sample`: FlashInfer's top-k, top-p or combined kernels, used only on CUDA with more than 16 SMs, a supported compute capability and `VLLM_USE_FLASHINFER_SAMPLER` not 0; FlashInfer does not expose post-filter log-probabilities | vLLM `vllm/v1/sample/ops/topk_topp_sampler.py` on `main`, Apache-2.0, read 2026-12-02 | – | GB10's 48 SMs pass the SM gate; whether vLLM treats compute capability 12.1 as supported was not checked |
| AIR top-k (iteration-fused radix select) and GridSelect | Zhang, Naruse, Li, Wang (NVIDIA), "Parallel Top-K Algorithms on GPU: A Comprehensive Study and New Methods", SC23 (November 2023) | not quoted: the paper's pages refused automated fetches on 2026-12-02 | Top-k over 248,320 logits. sparkforge already has an exact radix select for the QSA indexer: a threshold search over 256 sorted samples, then an 8-bit radix select in shared memory (code: `qsa_index_select`; `docs/kernels.md` Part 2, PR #32) |
| Per-row best value, its lowest id and the row's log-sum-exp in one kernel (`fn_row_best`, one 1,024-thread CTA per row, two passes over the row); a split form over 32 one-warp CTAs per row with an atomic last-arrival fold that keeps the same bits (`fn_row_best_max`, `fn_row_best_sum`); a per-row top-K by two 8-bit histogram passes over a BF16 order key, then a column-ordered scatter (`fn_row_topk`) | TensorFold `202e7e26a` (github.com/ashhart/TensorFold, Apache-2.0), `zig/kernels/cuda/flashnext_mtp.cu`; split added in commit `b75d16653`, 2026-11-21 | No timing published. The commit says one 1,024-thread CTA per row "fills one SM" on a one-row draft step, which is why the split exists | sparkforge's `argmax_rows` (1 CTA/row, 20.6 µs for 5 rows) and `sample_rows_partials` (48 CTAs × M rows, 332.6 µs for 5 rows) now cover the M-row verify shape (SHA-775). The 32-CTA-per-row split would still test cutting single-row `argmax_advance` latency or `sample_rows_partials` time |
| Block verification: verify the draft block jointly rather than token by token; accepts more drafts at temperature > 0 and leaves greedy output unchanged | Sun et al., via the basetenlabs/deepseek-ultrafast study (Elastic License 2.0, ideas only), SHA-775 comment, 2026-11-20 | – | An untried option for speculative decode at temperature > 0 |
| Sampler tests against an f64 host reference that replays the same Philox numbers, plus chi-square distribution tests | same SHA-775 comment | – | `verify` now runs a 10⁶-round chi-squared distribution test on speculative `accept_sampled` (SHA-775, `src/verify/accept.rs`); plain M = 1 `sample_temperature` still has only the replayed-Philox reference check, so a flaw shared by kernel and reference (SHA-962) still passes there |
| Draft `lm_head` over a 16,000-token shortlist of the 248,320 vocabulary, Flash Next MTP on one GB10 | [Kris Bailey, "Shortlist MTP Mostly Worked Around a Bad Kernel Choice"](https://huggingface.co/blog/krisbailey/shortlist-mtp-mostly-worked-around-a-bad-kernel-ch), 2026-09-05, read 2026-12-27; no code or license | One GB10, temperature 0, 256 tokens, engine not named: full vocabulary 26.6 (MTP2) and 25.2 (MTP3) tok/s, shortlist 27.6 and 27.7, after a low-M GEMM fix for SM121 that alone gave about 6.9%. The author's verdict: most of the shortlist's earlier gain came from the slow full-vocabulary kernel, not the shortlist | **Superseded here by full-vocab 4-bit draft head (SHA-781 PR #223, SHA-1484 PR #241):** instead of truncating the vocabulary, sparkforge scores all 248,320 tokens with an NVFP4 copy of `lm_head` (357.6 MB, 1.45–1.58 ms vs 3.8 ms for the 12-bit head), cutting MTP's four draft heads from 22% to 10% of the round without shortlist coverage risk |
| Adaptive MTP with 4 draft slots and a 47,149-token draft vocabulary, Flash Next on two Sparks | [ai-muninn, DGX Spark part 49](https://ai-muninn.com/en/blog/qwen38-flash-next-two-sparks-checkpoint), 2026-09-28, read 2026-12-27; no license stated | TP = 2 with expert parallel, not one GB10: 51.9 → 72.0 tok/s median; accepted tokens per step 3.154 on code, 1.226 on English and 0.114 on Chinese with the list (0.978 after adding 5,606 ids); "one MTP step takes 51 ms" | Confirmed why sparkforge used a full-vocabulary 4-bit draft head (SHA-781 / SHA-1484) rather than a truncated shortlist: a shortlist fails on out-of-list languages |
| Built-in MTP k = 2 on one Spark, vLLM with a PLE mmap patch | [classmethod, "DGX Spark single node: Flash Next vs GLM 3-bit vs 27B"](https://dev.classmethod.jp/en/articles/dgx-spark-single-node-flash-next-vs-glm-3bit-vs-27b/), 2026-09-06, read 2026-12-27 | One GB10, RadixArk NVFP4, C = 1, greedy, 256 tokens: 28.01 tok/s with MTP k = 2 against 17.51 without; no acceptance reported | Historical GB10 comparison point; sparkforge now runs MTP k = 4 at 55.3 tok/s and DFlash2 `--drafts auto` at 70.0 tok/s on the 8 A/B prompts against 31.6 plain (`bde21be`, `gpu_shared: no`, `cpu_shared: no`) |
| Throughput-aware verification length: the GPU picks how many drafts to verify from draft-side acceptance estimates and the measured target latency; block-parallel GDN verify kernels that store no state per token and rebuild every GDN layer's accepted state in one launch | [HybridSpec, arXiv 2611.04055](https://arxiv.org/abs/2611.04055) (Wang, Zhang, Liu, Li), 2026-11-02, CC BY 4.0, read 2026-12-27 (abstract only); no code link | GPU not stated in the abstract: 1.75–1.88× over autoregressive decoding at one request, greedy; GDN kernels 1.54–4.04× over default at lengths 4–16 | **Both halves now built in sparkforge:** dynamic verification length shipped as `--drafts auto` (SHA-1545, PR #265; host picks k ∈ {2, 4, 6, 7} from DFlash2 selector confidences and fixed round times, +7.8% over fixed 5 on 6 clean A/B prompts, reaching 70.02 tok/s on 8 A/B prompts and 68.94 tok/s on 6 real 4K/16K tasks in SHA-914); the GDN log-and-fold half shipped as `gdn_recurrence_m<M>` + `gdn_state_fold` (SHA-1432 / SHA-1493, [gdn-recurrence.md](gdn-recurrence.md)). What remains untried is moving the count choice onto the device (CUDA conditional graph nodes) and closing the remaining ~70 → 77 tok/s gap via calibrated confidence rules or top-2 tree verify (**SHA-1636**) |

## Open questions

- **Where do 20.6 µs (greedy) and 22.6–22.8 µs (temperature) go, against a 1.9 µs byte floor?** `argmax_advance` runs
  one CTA, so one SM reads the whole vocabulary (unverified inference: it is limited by one SM's load latency). The
  temperature pair spreads over 48 CTAs but adds Philox, two `logf` per token, an FP64 compare per candidate and a
  second launch, and lands in the same range (unverified: 20.6 µs is a graph time and 22.6–22.8 µs a `verify --bench`
  time, which are not directly comparable). Decision experiment: Nsight Compute on `verify`'s launches of all three
  kernels (as root, see [../gb10.md](../gb10.md#measuring-on-gb10)), and a 48-CTA greedy argmax with a last-CTA merge
  timed in the graph. Low priority: at M = 1 the prize is at most about 20 µs per step (0.06%), and in speculative
  rounds `argmax_rows` + `accept_greedy` is 0.5% of a round while `sample_rows_partials` + `accept_sampled` is 0.35 ms
  (about 0.5–0.7% of a 51–73 ms round).
- **Fold the sampler into `lm_head`?** The design lists F11, `lm_head` + sampling, as a planned fusion
  (`openspec/changes/add-inference-engine/design.md`, decision 7). Inference (unverified): `lm_head`'s CTAs could keep
  per-CTA best candidates, the last CTA to finish picks the token, and the logits write and re-read and one launch
  boundary go away. Decision experiment: build it on the greedy path and compare the 4K step in a same-session trace.
- **Reach the low-probability tail and validate the M = 1 distribution (SHA-962).** With 23 random bits per token
  (`sampler_ns::gumbel` in `src/codegen.rs`, shared by both `sample_temperature_partials` and speculative
  `sample_rows_partials`), the Gumbel noise spans only about 19.45 (from −2.81 to 16.64), so a token 20 or more logits
  behind the leader, at the sampling temperature, can never be sampled for any seed; the M = 1 `verify` reference uses
  the same bucket formula and cannot catch it (SHA-962, from two codex-review cycles of PR #68). The same ticket
  rejects temperatures that round to zero in `f32` (`--temperature 1e-50` becomes greedy and ignores `--seed`; the
  speculative path already clamps at `MIN_TEMPERATURE = f32::MIN_POSITIVE` and runs a 10⁶-round chi-squared test on
  `accept_sampled`, code: `VERIFY_ROWS` in `src/codegen.rs`, `src/verify/accept.rs`). Decision experiment (SHA-962):
  draw more random bits per token, test with controlled random words that a token 20 logits behind wins for some word,
  compare tail mass against analytic softmax with an independent check, and time both `sample_temperature` and
  `sample_rows_partials` in `verify --bench` before and after; more Philox words per token cost more Philox calls
  (unverified).
- **Close the ~70 → 77 tok/s speculative gap: calibrated confidence rule and top-2 tree verify replay (SHA-1636).**
  `--drafts auto` (`CountRule` in `src/speculation.rs`, fixed `a = -0.5, b = 0.7`, `{2, 4, 6, 7}`) reaches 70.02 tok/s
  on the 8 fleet A/B prompts and 68.94 tok/s on 6 real 4K/16K tasks (measured: SHA-914), whereas knowing every round's
  count beforehand bounds the 8 short prompts at 77.07 tok/s (unverified oracle bound from offline replay on measured
  rounds: `probes:SHA-1545-draft-scores/README.md`). Decision experiment (**SHA-1636**, zero-GPU offline replay on
  existing `sparkforge-probes` recordings): (1) measure the `{2, 4, 6, 7}` count shares to decide whether `SHA-1313`'s
  M = 8 tensor-core MXFP8 GEMV pays off; (2) test leave-one-out richer or online-calibrated confidence rules; and
  (3) measure the top-2 candidate hit rate on rejected position-1/2 drafts before building any tree-verify kernel.
- **Combined `--repeatable`, `--mtp 4` and seeded sampling test (SHA-1587).** `--repeatable` (SHA-1546, PR #261) makes
  chunked prompts deterministic, and seeded sampling already repeats with `--token-by-token --mtp 4` (SHA-775) and
  `--drafter --drafts auto` (SHA-1545), but nothing yet tests `--repeatable`, `--mtp 4` and seeded sampling together
  (open test gap: **SHA-1587**).

## How MTP changes the sampler

MTP speculative decoding (**SHA-775**, merged in PRs #227–#229, 2026-12-30; followed by **SHA-1484** 4-bit draft head
PR #241, **SHA-1432** verify widths PR #235 and **SHA-1493** one-launch GDN recurrence PR #250) drafts k = 1..4 tokens
with the MTP layer and verifies them in one M = k + 1 pass. DFlash2 (**SHA-884**, PR #258) and dynamic draft counts
(**SHA-1545**, PR #265) reuse the same verify-row sampler and accept kernels (`argmax_rows`, `sample_rows_partials`,
`accept_greedy[_d<k>]`, `accept_sampled[_d<k>]`, code: `round_kernels` in `src/codegen.rs`). Per speculative round:

- **Draft scoring.** Under `--mtp`, each draft runs at M = 1 through `gemv_lm_head_draft` (the 4-bit NVFP4 copy of
  `lm_head`, on by default since SHA-1484; full head with `--mtp-draft-head off`) and `argmax_rows` (1 row, code:
  `src/engine/mtp.rs`). Under `--drafter`, DFlash2 projects all k drafts in one `gemv_lm_head_draft_m<k>` launch and
  picks each draft and its selector confidence via `dflash_topk` + `dflash_topk_merge` + `dflash_select` (19.7 + 6.4 +
  14.5 µs at 8 block rows, measured: `probes:runs/2026-12-31-SHA-1545-drafter-bench`, `gpu_shared: no`, `cpu_shared:
  no`; [dflash2-drafter.md](dflash2-drafter.md)).
- **Verify over k + 1 rows (greedy).** `argmax_rows` runs one 1,024-thread CTA per verify row with the same lowest-id
  tie rule and NaN/infinity handling as `argmax_advance` (code: `VERIFY_ROWS` in `src/codegen.rs`). `accept_greedy`
  (or `accept_greedy_d<k>` under `--drafts auto`) keeps the longest prefix of drafts equal to their row's argmax plus
  the target's token at the first mismatch or bonus position, updates position/history/ring/counters on device, and
  enforces stop tokens and token budget (code: `ACCEPT` in `src/codegen.rs`). Because every verify row's logits are
  bitwise those of an M = 1 step ([gemv-m2-5.md](gemv-m2-5.md#design-constraints-already-decided)), greedy output is
  identical with speculation on or off from the same prompt state.
- **Verify over k + 1 rows (temperature > 0, built in SHA-775).** Drafts stay greedy (one-hot proposal `q`, matching
  the fleet engine), so standard rejection sampling (Chen et al. 2023) reduces to accepting draft `d` at row `i` with
  target probability `p_i(d)` and, on rejection, drawing from `p_i` with `d` excluded. `sample_rows_partials` (48 CTAs
  × M rows) computes each row's online `max` and `sum(exp(z/T - max))` over finite logits, `+inf` count, the draft's
  logit, and two Gumbel-max candidates using the same Philox noise — one over all tokens and one excluding the draft
  (code: `VERIFY_ROWS` in `src/codegen.rs`). `accept_sampled` (or `accept_sampled_d<k>`) reduces the 48 partials per
  row, tests `u < p_i(d)` with a 53-bit uniform from Philox group `ACCEPT_GROUP`, emits the excluding candidate on the
  first rejection or row k's full candidate if all drafts pass, and advances `rng_offset` by k + 1 (code: `ACCEPT` in
  `src/codegen.rs`). Probabilistic drafts (`q` not one-hot, `max(0, p − q)`) remain unbuilt (non-goal of SHA-775).
- **Acceptance sets the payoff.** gb10-kernel-lab measured 82% acceptance on live traffic (92%, 86%, 79%, 72% by draft
  position, about 4.3 tokens per step) and 47–58% on the A/B prompt (measured in vLLM: lab:REPORT.md §5).
- **Acceptance length by k on the fleet suite** (SHA-884 `bench.py`: eight prompts, two each of code, math, prose and
  chat; 384 tokens; temperature 0, thinking off). vLLM's MTP k = 4 on spark-5 accepted 0.778, 0.567, 0.398 and 0.287 of
  drafts at positions 0–3 (accepted over drafted, so each already includes the earlier positions' rejections), for an
  acceptance length (tokens per verify step) of 3.03 and 51.60 tok/s; k = 3 gave 2.74–2.76 and 50.99–51.08 tok/s
  (measured in vLLM: probes:SHA-884-dflash2-acceptance/README.md, runs 1 and 3, 2026-12-18). Summing the positions gives
  1.78, 2.35, 2.74 and 3.03 for k = 1..4 (unverified: it assumes a shorter chain accepts its first positions at the same
  rates; the k = 3 sum matches the k = 3 measurement).
- **sparkforge MTP acceptance and speed on the same 8 prompts (384 tokens, temperature 0).** At k = 4 with
  `--token-by-token`, sparkforge accepted 0.761, 0.562, 0.409 and 0.281 by draft position (3.004 tokens/round over
  1,020 rounds; measured: probes:runs/2026-12-29-SHA-775-tbt-mtp4-p0 to -p7, `510ed78`), and with chunked ingest
  0.793, 0.584, 0.401, 0.290 (3.061/round; probes:runs/2026-12-28-SHA-775-mtp4-p0 to -p7, `410a89b`), both within 0.02
  per position of vLLM. Scored with the 4-bit `lm_head` copy (SHA-1484), acceptance stayed equal: 0.762, 0.563, 0.404
  and 0.281 (3.010/round) vs 0.758, 0.559, 0.408 and 0.279 (3.004/round) on the full head in the same session
  (measured: probes:runs/2026-12-30-SHA-1484-tbt-on-p0 to -p7 and -tbt-off-p0 to -p7, `55547ff`). Combining the 4-bit
  draft head (SHA-1484), faster verify widths (SHA-1432) and one-launch GDN recurrence (SHA-1493) brought `--mtp 4` to
  **55.26 tok/s** (57.9 ms/round, 3.010 tokens/round; all 16 base/change runs `gpu_shared: no` and `cpu_shared: no`,
  against 52.39 tok/s and 61.0 ms/round before SHA-1493; measured: `probes:SHA-1493-mtp-recurrence-once`, `e8149f9` vs
  `f9eb3e1`). At k = 3 (acceptance 0.777 / 0.574 / 0.414, 2.765 tokens/round), `--mtp 3` tied `--mtp 4` on the 7
  prompts where both runs read `gpu_shared: no` and `cpu_shared: no` (57.6 vs 57.5 tok/s; prompt 5 of `--mtp 3` had an
  early load-time `cpu_shared: yes` reading and is not cited; `docs/performance.md` §1).
- **DFlash2 and dynamic draft count (`--drafts auto`, SHA-884, SHA-1545, SHA-914).** On the 8 A/B prompts with fixed
  DFlash2 draft counts (`ba47f7f` / `21ee622`, 4-bit draft head, 8-row blocks, greedy, 384 tokens, `gpu_shared: no`,
  `cpu_shared: no`), 5 drafts was the best fixed count at **63.78 tok/s** (57.3 ms/round, 3.31 tokens/round, acceptance
  0.775 / 0.564 / 0.400 / 0.311 / 0.256), vs 59.07 / 62.38 / 63.36 / 61.74 at 3 / 4 / 6 / 7 drafts (measured:
  `probes:SHA-884-generate/logs` and `logs-2`). With `--drafts auto` (SHA-1545, PR #265, default on 8-row blocks), the
  host reads the 7 selector confidences (`c = logit q` over 16 candidates) after each round, estimates conditional
  acceptance `p = sigmoid(-0.5 + 0.7 c)`, and replays the captured graph for `k ∈ {2, 4, 6, 7}` maximizing
  `E(k) − rate × T(k)` (code: `CountRule` in `src/speculation.rs`). On `5227b5e` (`gpu_shared: no`, `cpu_shared: no`),
  `--drafts auto` gained **+7.8%** over fixed 5 on the 6 unshared short A/B prompts (74.45 vs 69.08 tok/s) and
  **+10.3%** on 6 long 4K/16K prompts in one load (69.69 vs 63.19 tok/s, fixed 5 run through auto's graphs), with
  round-by-round replay adding 0.07 ms/round at 7 drafts on the long prompts (of which ~0.06 ms is one extra drafted
  block per run, unverified inference; measured: `probes:SHA-1545-draft-scores/README.md`). In the final `SHA-914`
  series at `28d236a` (2027-01-02, `gpu_shared: no`, `cpu_shared: no`), DFlash2 with `--drafts auto` reached
  **70.02 tok/s** mean across all 8 A/B prompts (range 46.5–94.5, 3.462 tokens/round, acceptance per verified round
  0.779 / 0.559 / 0.653 / 0.508 / 0.702 / 0.575 / 0.654 — non-monotone because higher positions are verified only on
  high-confidence rounds) vs vLLM DFlash2's **60.91 tok/s** (1.15×, HTTP), and **68.94 tok/s** mean across 6 real tasks
  at 4K and 16K (code, arithmetic, prose) vs vLLM DFlash2's **60.82 tok/s** (1.13×, ahead on all 6 tasks by 1.05× to
  1.37×; measured: `probes:SHA-914-final-bench/results-28d236a.md`, `README.md`). Further closing the gap toward the
  77.07 tok/s oracle bound is tracked in **SHA-1636**.
- **Greedy parity holds, given an ingest that repeats.** With `--token-by-token`, plain decode, `--mtp` (k = 2, 3, 4,
  with or without `--mtp-index-share` or `--mtp-draft-head`), `--drafter --drafts <fixed>` and `--drafter --drafts auto`
  emit identical ids on all 8 A/B prompts (and all 6 long 4K/16K tasks from a shared prompt state for DFlash2;
  measured: SHA-775 `tbt-*`, SHA-1484, SHA-884 `logs`/`logs-2`, SHA-1545), and seeded sampling repeats identically
  (`--temperature 0.7 --seed 7` in SHA-775 `tbt-t07-seed7-a`/`-b`; `--temperature 0.8` with one seed in SHA-1545
  `gen-auto-seeded-1`/`-2`). Default chunked ingest does not repeat bit for bit: its MoE down adds expert outputs with
  bf16x2 atomics (code: `Combine::Atomic`, `src/engine/chunk.rs`), so at a near-tie the first token flips between runs
  with or without MTP (measured: plain prompt 4 gave 36, 760, 36, 760 over four runs, `p4-first-plain-1..4`; `--mtp 4`
  gave 760, 760, 36, 760). Passing `--repeatable` (SHA-1546, PR #261) switches chunked MoE down to fixed-order addition
  (+0.64 s on a 16K prompt, same decode speed; 30/30 prompts repeat identically, measured: `probes:SHA-1546-repeatable`);
  testing `--repeatable`, `--mtp 4` and seeded sampling together remains open (**SHA-1587**).
- **The sampler's share of a round.** In the SHA-775 round trace, `argmax_rows` (5 launches a round) and `accept_greedy`
  took 0.31 and 0.04 ms of a 73.3 ms round, 0.5% together (measured share, PDL overlap removed: probes:SHA-775-mtp/
  round-shares.txt from runs/2026-12-28-SHA-775-round-nsys; that run says `cpu_shared: yes` from nsys itself, so the
  shares are for planning). The sampler is not where a speculative round's time goes; the four draft `lm_head` reads
  were 22% of the SHA-775 round before SHA-1484's 4-bit copy cut them to 10.0% (6.4 ms; `docs/performance.md` §1).

**Speculative sampler decision experiment (SHA-775, completed 2026-12-29).** The bar was a 5-row kernel returning max,
lowest id and log-sum-exp per row that costs no more than one `argmax_advance` on the greedy path and matches
`argmax_advance` bitwise on every row. Cold-L2 medians in isolation (measured: probes:runs/2026-12-29-SHA-775-mtp-kernels-bench-3,
sparkforge `7851da7`, spark-5, CUDA 13.0.88, `gpu_shared: no`, `cpu_shared: no`, 0 failing rows):

| kernel | what it does | µs |
|---|---|---|
| `argmax_rows` | best value and lowest id of each of 5 rows, ties, NaN and infinities as `argmax_advance` | 20.6 |
| `sample_rows_partials` | Gumbel-max partials of 5 rows at temperature, with each row's softmax sum for acceptance | 332.6 |
| `accept_greedy` | longest matching prefix plus the target's token, writes the round's tokens and count | 4.1 |
| `accept_sampled` | rejection sampling per position, then the residual or bonus draw | 17.7 |

`argmax_rows` costs what one `argmax_advance` row did (20.6 µs, above), so the decision experiment's bar is met.
The sampled path is about 0.35 ms a round, under 0.7% of a 51–73 ms round; at temperature 0 the sampler is 0.5% of
the round in the graph (above). Under `--drafts auto` (SHA-1545), `round_kernels` emits one `accept_greedy_d<k>` and
`accept_sampled_d<k>` pair per candidate count (`2, 4, 6, 7`), sharing `argmax_rows` and `sample_rows_partials` over
8-row buffers sized for the widest pass (code: `src/codegen.rs`).

## Measuring the sampler on GB10

1. `verify <config> --bench` times the temperature pair as one row (`sample_temperature`) and checks greedy without
   timing it (note that its logits buffer is reused across launches). `verify <config> --mtp 4 --bench` also checks and
   times `argmax_rows`, `sample_rows_partials`, `accept_greedy` and `accept_sampled` (including the 10⁶-round
   chi-squared distribution check on `accept_sampled`, code: `src/verify/accept.rs`).
2. For the in-graph time, a node-level `PROFILE=nsys` trace of `generate` and `byte_budget.py`, which lists the
   sampler under "kernels with no planner bytes". Run greedy and temperature separately: the graph holds one or the
   other. Any work on spark-5 (including stopping the `:8112` Flash Next lane for a full-model run) needs the user's
   go-ahead first.
3. Any change to the random-number path must keep `verify`'s exact-id check against the replayed Philox reference and
   `accept_sampled`'s chi-squared check; SHA-962 adds an independent distribution check for M = 1 `sample_temperature`,
   and SHA-1587 adds combined `--repeatable` + `--mtp 4` + seeded sampling coverage.
