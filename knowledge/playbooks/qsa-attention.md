<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# Playbook: QSA sparse attention and the indexer (decode and prefill)

Last checked: 2026-12-30 (SHA-1315 planning check at sparkforge `2b589f6`: published QSA decode and verify work
searched 2026-12-10 to 2026-12-30); 2026-12-28 (SHA-1407: the prefill attention's score scale and `verify`'s checks, no
new search); 2026-12-27 (the prefill kernels, SHA-757; published QSA prefill work searched 2026-12-02 to 2026-12-27; before that
2026-12-10 (sparkforge `7514697`; published work looked up 2026-12-02 (`bcc88bb`, PR #82 then open,
since merged as `71ae378`) and again for FlashInfer v0.7.7 in SHA-1194; status lines corrected 2026-12-05; 2026-12-24,
SHA-1318: one post and the papers it cites, not a new search;
2026-12-25, SHA-1319: the select bench's flush only)). Labels and source names are
defined in [../README.md](../README.md); hardware numbers are in [../gb10.md](../gb10.md).

**Scope:** one decode token through a QSA (query-selected sparse attention) layer of Qwen3.8 Flash Next: 12 of its 48
layers, every fourth (code: `layer_types` in `configs/qwen3.8-flash-next-nvfp4.json`). Kernels, in launch order:
`qsa_index_prep` (index query norm and RoPE, raw key ring, group compression), `qsa_index_select` (score every
compressed 4-token group, keep the best 512), `qsa_qk_norm_rope_kv_append` (q/k norm and RoPE, FP8 K/V append) and
`qsa_sparse_attention` (attention over the selected positions, with the sigmoid output gate). The input and output
projections (`gemv_qsa_in_proj`, `gemv_qsa_o_proj`) are GEMVs and live in [gemv-m1.md](gemv-m1.md). The dense decode
attention of the Llama and Qwen3-30B-A3B paths (`attn_decode_split` + `attn_decode_combine`) has a short section at
the end. The three `qsa_prefill_*` kernels run the same layer over a prompt chunk. They have their own section, "Prefill"; every
other section is about decode. The chunk runner calls them for every `generate` prompt (SHA-1361).

Shapes (code: the config and `src/plan.rs`): 24 query heads, 2 KV heads (GQA group 12), head_dim 256, partial RoPE on
64 dimensions. Indexer: 4 query heads of 128 against 1 key head, groups of 4 positions, budget 2,048 positions, so the
selection holds 512 groups plus up to 3 trailing tokens of the incomplete group: **2,051 positions at most**, padded
with -1. K and V are FP8 E4M3, 1,024 bytes per token per layer (2 KV heads × 256 × K and V). Compressed indexer keys
are bf16, 256 bytes per group (64 bytes per token per layer), as b12x's QSA contract requires (code: `INDEXER_KEY_BYTES`
and the planner note on the KV format in `src/plan.rs`).

## The limit

Unlike the GEMVs, decode attention here is not bounded by DRAM bandwidth. Its bytes are small and fixed once the
context passes 2,048 tokens:

- **Attention reads at most 2.10 MB per layer** (2,051 positions × 1,024 bytes; code: `hybrid_ctx_bytes` in
  `src/plan.rs`), 8.0 µs at 262.6 GB/s, 96 µs per step for 12 layers. The kernel runs at 42 µs per launch in the
  graph (measured, below), so the byte floor is not what bounds it.
- **The indexer scan grows with context:** 256 bytes per completed group, 2.1 MB per layer at 32K and 16.8 MB at
  262K (code: same function). At 262K that is 64 µs at 262.6 GB/s per layer, the only part of a QSA layer whose
  bytes grow without limit.

What bounds attention instead (unverified inference from the measurements and the code below; the decision experiments
are under "Open questions"):

1. **Dependent latency.** The selected positions are known only after `qsa_index_select`'s last CTA finishes, and
   each position is a scattered 256-byte K row and 256-byte V row per KV head (code: the layout
   `((position × KV + kv) × D)` in `src/codegen.rs`). A walk over 2,051 positions is a chain of load, dot product,
   reduction and online-softmax update; how many such chains run at once sets the time.
2. **Parallelism.** Both the original kernel and PR #82's rewrite, now on main, launch one CTA per query head: 24 CTAs
   on 48 SMs (code: `grid: [heads, 1, 1]` for `qsa_sparse_attention` in `generate`, `src/codegen.rs`). Half the SMs
   have no attention work.
3. **Redundant reads.** Each KV head's rows are read by its 12 query-head CTAs: about 25 MB of L2-to-SM traffic per
   launch for 2.1 MB of unique bytes (code-derived arithmetic). Whether the repeats come from L2 or DRAM in the graph
   was not measured.
4. **Fixed per-launch costs:** staging the selection, the merge across lane groups and warps, the output gate.

The gb10-kernel-lab study reached the same conclusion for vLLM's b12x selected-position kernel on this GPU and model:
one layer's FP8 K/V fits the 24 MB L2, the harness hit L2 98% of the time, and attention is not DRAM-bound, so the
fixes targeted in-SM latency (measured, lab: lab:REPORT.md §2.3, §9.1; prefill shapes, vLLM's kernel, not
sparkforge's).

**How much is left.** At 4K the four QSA kernels take 0.84 ms of the 34.3 ms step (measured, table below), against
6.5 ms that the bandwidth-bound kernels spend over their floor at 273 GB/s
(measured: probes:SHA-916-decode-byte-budget/budget-sha915-4096.md). If attention ran at its byte floor it would save
about 0.41 ms per step (0.51 − 0.096; unverified arithmetic). QSA is not the largest decode gap at 4K; the indexer
scan is what grows at long context (see the context sweep).

## Current best on GB10

Isolated numbers are `verify configs/qwen3.8-flash-next-nvfp4.json --bench` on spark-5 (GB10, CUDA 13.0, driver
580.178.04). Graph numbers are the node-level trace at positions 4096–4351 with the PR #82 kernel stacked on the
SHA-774 runtime, sparkforge `14be126` / `b5efc54` (same kernel code) (measured:
probes:runs/2026-12-01-SHA-915-nsys-node-4096, joined in probes:SHA-916-decode-byte-budget/budget-sha915-4096.md and
probes:SHA-774-flash-next-runtime/context-sweep/analysis-sha915-n4096.txt).

| kernel | launch shape (code) | isolated | in graph at 4K: per launch, per step (12 layers) | How known |
|---|---|---|---|---|
| `qsa_index_prep` | 1 CTA × 128 | 6.1 µs | 6.5 µs, 0.078 ms | measured: probes:runs/2026-12-02-SHA-915-verify-rebased-6e9c8d5, budget |
| `qsa_index_select` | 96 CTAs × 256, last CTA selects | 4.1 µs at context 1; 12.9 µs at 2,051 (512 groups, 128 KB of keys); 35.2 µs at 32K (2.1 MB) (one run each, read flush, SHA-1319); 130.9–152.6 µs at 262K (16.8 MB, 110–128 GB/s, 42–49% of peak), keys from DRAM. **Stale:** 13.4–13.5 µs at 2,051 and 36.3–37.3 µs at 32K, taken with the write flush (item 7 below) | 18.2 µs (about 1,060 groups), 0.218 ms | measured: baseline run probes:runs/2026-12-01-SHA-baseline-main-835712a-qwen3.8-flash-next-nvfp4 and three SHA-915 verify runs; 2,051 and 32K: probes:runs/2026-12-25-SHA-1319-verify-final |
| `qsa_qk_norm_rope_kv_append` | 26 CTAs × 256 (24 q + 2 KV heads) | checked exactly, not timed | 3.0 µs, 0.035 ms | measured: same runs |
| `qsa_sparse_attention`, original kernel (main up to `bcc88bb`, replaced by PR #82) | 24 CTAs × 256, one position at a time | 937 µs, K/V warm in L2 | 1,954 µs, 23.5 ms (sparkforge `d73117e`) | measured: probes:runs/2026-12-01-SHA-915-baseline-old-kernel, probes:SHA-774-flash-next-runtime/README.md §4 |
| `qsa_sparse_attention`, PR #82 (on main since `71ae378`) | 24 CTAs × 256, 32 lane groups per CTA | 32.8 µs (65 GB/s of planned bytes, 25% of peak), K/V warm in L2; 33.2 µs at review cycle 2 | 42.0 µs median, p90 43.0, max 183.9 (42.6 µs mean), 0.50–0.51 ms | measured: probes:runs/2026-12-02-SHA-915-verify-rebased-6e9c8d5, probes:runs/2026-12-02-SHA-915-cycle2-verify-flash-next, trace |
| `qsa_sparse_attention`, tensor cores (SHA-1315) | 17 splits of 128 slots × 2 KV heads × rows CTAs of 128 threads (4 warps); QK on BF16 and PV on FP16 `mma.sync`; the last CTA merges the splits in order | 16.4 µs at the merged head `b941c96`, K/V warm in L2 (14.4 µs before the review fixes, 15.2 µs after cycle 1 at `010faf3`; one quiet run each, so whether the +2.0 µs is the fixes' cost or run-to-run spread is unresolved) | Graph times measured at `c6fc951`, before the review fixes; `b941c96` was not traced, and an isolated rise of up to 2 µs per launch would not change any comparison below, each against its own margin: attention alone 10.2 µs per launch (33.3 against 43.5), attention + `gemv_qsa_o_proj` 15.9 µs per layer (86.1 against 102.0), the verify pass 135.0 µs per layer (43.1 against 178.1): 32.6 and 33.3 µs added per launch (medians of 756, two quiet traces; spans 61.7 and 62.8 µs), 0.39 ms per step. Main's PR #82 kernel in the same session: 43.5 µs added (span 79.9 µs), 0.54 ms. Attention and `gemv_qsa_o_proj` together: 85.4–86.1 µs per layer against main's 102.0 µs. Whole step 31.44 against 31.56 ms (traced); untraced decode 31.11 / 31.72 against 31.27 / 31.22 tok/s, no change beyond run-to-run spread | measured: probes:runs/2026-12-30-SHA-1315-cycle2-verify-bench-2337Z, probes:runs/2026-12-30-SHA-1315-tc-verify-bench, probes:runs/2026-12-30-SHA-1315-nsys-decode-4k-{branch,base,s2-branch}, probes:runs/2026-12-30-SHA-1315-plain-4k-r{1,2}-{branch,base}, probes:SHA-1315-qsa-decode-tc/trace/added.py |
| `qsa_sparse_attention_rows`, the MTP verify pass at M = 5 (SHA-1315) | as above with one grid row per verify row, at the verify pass's row strides | 31.7 µs for 5 rows at `b941c96` (31.4 before the review fixes, against 71.8 µs for 5 one-row launches); each row bit for bit as its one-row launch | 43.1 µs added per layer (median of 264; 42.2 in a CPU-shared repeat), against 178.1 µs for main's 5 one-row launches (median of 252), about 1.6 ms per round at 4K. Rounds on the A/B prompts (positions under 420) cost 0.2–0.5 ms less than main's | measured: probes:runs/2026-12-30-SHA-1315-cycle2-verify-bench-2337Z, probes:runs/2026-12-30-SHA-1315-tc-verify-bench, probes:runs/2026-12-30-SHA-1315-nsys-mtp4-4k-branch, probes:runs/2026-12-30-SHA-1315-nsys-mtp4-4k-s2-base, probes:runs/2026-12-30-SHA-1315-tbt-mtp4-p{0..3}-{branch,base}, probes:SHA-1315-qsa-decode-tc/trace/verify_attn.py |
| All four QSA kernels, 48 launches | – | – | 0.84 ms of a 34.3 ms step (2.5%) | measured: budget |

**"In graph" under PDL (SHA-1315, 2026-12-30).** With programmatic edges a kernel starts before its predecessor ends,
so its span includes the wait. The SHA-1315 rows give the time a launch adds to the step: its end minus the later of
its start and the previous kernel's end on the stream (`trace/added.py` in probes:SHA-1315-qsa-decode-tc). Overlap with
the next kernel still moves time between neighbours, so compare a kernel together with the one after it.

**Stale context (2026-12-30):** the kernel body is unchanged since `71ae378` apart from its list length, now a template
parameter so the MTP layer's `qsa_sparse_attention_shared` can hold a longer list (code: `QSA_SPARSE_ATTENTION` in
`src/codegen.rs`, `cbbde90`). The step around it has changed since the 2026-12-01 trace (PDL, the one-pass mixer and
others), so re-measure the 42.0 µs graph time before citing it as today's. Re-measured 2026-12-30 under PDL (SHA-1315's base
traces, main `660cca7`): 43.5 µs added per launch, span 79.9 µs.

Main runs PR #82's `qsa_sparse_attention` (SHA-915), merged on 2026-12-02 as `71ae378` (code: `HYBRID_ATTENTION` in
`src/codegen.rs`); the page was written at `bcc88bb`, before the merge, when main still ran the original kernel. Its
ticket target was at most 1 ms per step for 12 layers and decode at 4K and 32K within 5% of the 103-token rate; both
are met (measured, below).

### Decode by context

Full checkpoint, `generate`, greedy, 256 tokens, the same pre-tokenized prompts for both engines (one repeated passage;
a speed test, not a quality test). Prefill was token by token, so every prompt token replayed the decode graph (now `--token-by-token`).

| context (tokens) | sparkforge before SHA-915 (`d73117e`) | sparkforge with PR #82's kernel (`14be126`) | vLLM + b12x, MTP off, same host |
|---|---|---|---|
| 103 | 26.8 tok/s (27.36 in the SHA-774 run) | 29.48 | 28.63 |
| 512 | 24.45 | not run | not run |
| 1,024 | 21.22 | not run | not run |
| 2,048 | 17.52 | not run | not run |
| 4,096 | 17.51 (17.42 in the SHA-774 run) | 28.81 (planner ceiling 31.90) | 28.33 |
| 16,384 | not run | not run | 28.13–28.39 |
| 32,768 | 17.24 | 28.65 (planner ceiling 31.81) | 28.15 |
| 131,072 | 16.89 | not run | 27.42 |
| 262,144 | not run | not run | not run |

How known: measured. Before: probes:runs/2026-12-01-SHA-774-ctx-sweep-{512,1024,2048,4096} and
probes:SHA-774-flash-next-runtime/README.md §1 and §4. After:
probes:runs/2026-12-01-SHA-915-ctx-sweep-{smoke,4096,32768}. vLLM: the same README, §3 and §6. With PDL (SHA-948, also
unmerged) on top, 29.88 tok/s at 4K (measured: probes:SHA-948-pdl/README.md, quoted in `docs/performance.md`). Time to
first token, still token by token: 140 s at 4K and 1,129 s at 32K with the new kernel (measured: README §5).

## What the measurements say

1. **Before the rewrite, attention was the whole context cost.** From position 64–128 to 4096–4351 the step grew
   22.54 ms, of which `qsa_sparse_attention` was 22.40 ms; every other kernel changed by less than 0.12 ms. The step
   rose from 33.8 ms at position 0 to 57.2 ms at 2,048 and stayed flat to 4,351, because the selection stops growing at
   2,051 positions (measured: probes:SHA-774-flash-next-runtime/context-sweep/analysis-n4096.txt).
2. **After it, decode is nearly flat with context to 32K.** The step is 33.64 ms at position 0, 34.16 ms at 2,048 and
   34.22 ms at 4,096; from position 64–128 to 4096–4351 it grows 0.67 ms, of which attention is 0.40 ms and
   `qsa_index_select` 0.12 ms (measured: analysis-sha915-n4096.txt). Decode at 32K is 0.19 ms per token slower than at
   4K (28.65 against 28.81 tok/s; unverified arithmetic from measured rates). Above 32K nothing is measured with the new
   kernel.
3. **The rewritten kernel is still latency-bound.** It reads 2.10 MB per launch and runs at 19% (graph) to 25%
   (isolated) of the 262.6 GB/s rate. What changed in PR #82 was parallelism inside each head's CTA, not the launch
   shape: 32 lane groups of 8 lanes, each lane holding 32 dimensions; each group walks its share of the positions two
   keys at a time with 16-byte FP8 loads (`__ldg`), its own running max, sum and accumulator; then an XOR butterfly
   inside the warp and a fixed-order fold across warps, so the output is deterministic (code: PR #82 diff of
   `src/codegen.rs`). The ticket's other two proposals, splitting positions across CTAs and sharing K/V across the 12
   query heads of a KV head, were not needed to meet its target and are still untried (code: stated in the PR #82 body).
4. **The original kernel's cost was one block barrier per position.** 24 CTAs, 33 registers, 32 bytes of shared memory;
   each CTA walked all 2,051 positions with a block-wide sum (two `__syncthreads`) and two `expf` per position: 0.95 µs
   per position, 1,954 µs per launch in the graph (measured: SHA-915 description from the trace; code: the kernel at
   `bcc88bb`).
5. **The only Nsight Compute report of the new kernel is not representative.** It profiled `verify`'s first launch, the
   context-1 case with one selected position: 14.1 µs, 128 registers, 21% achieved and 33% theoretical occupancy, 0.25
   waves, `long_scoreboard` 12.6 and `barrier` 10.6 cycles per issue (measured:
   probes:SHA-916-decode-byte-budget/ncu-summary-b5efc54.txt, with the caveat in that directory's README). The register
   count and grid hold at full width; the stall mix does not.
6. **The indexer's scan reaches about half the peak at 262K, and the select has a fixed tail.** The select takes
   4.1 µs with no groups and 12.9 µs at 512 groups, whose 128 KB would take under 1 µs to read at the peak; at 262K
   it moves 16.8 MB at 110–128 GB/s (measured, table above). Inference (unverified): the last CTA's serial threshold
   search, radix select and sort are most of the time up to a few thousand groups, and the scan dominates beyond. The
   threshold search almost always gathers its candidates in one pass; a miss costs a second pass (seed 5: 161.2 µs
   against 124.6–131.6 µs for seeds 1, 3 and 7, before the PR #53 bench change) (measured: `docs/kernels.md` Part 4).
7. **The select bench changed at PR #53; do not compare across it.** Before, keys could sit in L2 (122.0–126.2 µs at
   262K); after, L2 is evicted and keys come from DRAM (151.6–151.9 µs), and the base revision reads the same in the
   new bench (measured: probes:runs/progression.md, "QSA indexer select";
   `openspec/changes/archive/2026-11-29-qsa-select-bench-cold-keys`). Within the new bench, sessions on 2026-12-01 and
   2026-12-02 read 130.9–152.6 µs at 262K for the same kernel, the slowest 17% above the fastest (measured: the four verify runs in the
   table). Compare against a same-session base.
   **It changed again in SHA-1319.** The eviction used to write 72 MiB of zeros, and writing those dirty lines back slowed
   the first timed launches. It now reads. In 40 paired trials in each of two runs the old flush read 0.19 and 0.25 µs
   high at 2,051 (under 2%) and 1.18 and 0.84 µs high at 32K (about 3%), with no measurable difference at 5 or 262K (measured:
   probes:SHA-1319-select-flush/README.md). Times at 2,051 and 32K from before the change are stale by that much.
   Setup's own writes leave L2 dirty too: with no flush, the first launches were as slow as with the write flush.
8. **Isolated and graph times disagree, in the slow direction for attention.** `verify` times attention with K/V warm
   in L2 (32.8 µs); the graph reads 42 µs (measured: probes:SHA-774-flash-next-runtime/README.md §5, trace).
   Inference (unverified): in the graph the selected rows come from DRAM, since the step streams 7.3 GB through the
   24 MB L2 between two visits to a layer, and the kernel overlaps its neighbours.
9. **vLLM's attention on the same GPU is in the same range.** In vLLM's Flash Next decode with one request, full
   attention is 1.0% of GPU kernel time (measured, lab: lab:REPORT.md §6). b12x's decode split path, merge included,
   takes 48.5 µs at 1 row before the lab's patch and 49.6 µs after (measured, lab: lab:REPORT.md §9.8; vLLM's
   kernel). Inference (unverified): sparkforge's 42 µs in the graph is comparable, but the harnesses differ (paged
   BF16-converted tiles there, cache state not matched).
10. **FP8 K/V numerics are checked only against the same bytes.** Keys are rounded to bf16 after norm and RoPE, then
    converted to E4M3 with saturation and no scale; values are converted straight from the projection (code:
    `qsa_qk_norm_rope_kv_append` in `src/codegen.rs`). The f64 reference `qsa::sparse_attention` decodes the stored E4M3
    bytes, so its 6.52e-3 error (tolerance 1/64) measures the kernel's arithmetic, not FP8 quantisation (code:
    `src/qsa.rs`). Greedy ids against vLLM agreed for the first 12 tokens of the smoke prompt and then differed, before
    the rewrite; teacher-forced parity (SHA-773) is pending (measured: probes:SHA-774-flash-next-runtime/README.md §2).
11. **Before SHA-1315 the MTP verify pass ran attention once per row** (historical baseline; since SHA-1315 each of
    the 12 QSA layers takes one `qsa_sparse_attention_rows` launch over its 5 rows, measured under "Current best"; the
    MTP layer's launches are unchanged). It launched the one-row `qsa_sparse_attention` for each of its
    5 rows, one after another, so a speculative round had 65 attention launches: 60 in the 12 QSA layers and 5 in the
    MTP layer (code before SHA-1315: the `Stage::Qsa` arm of `src/engine/verify_pass.rs`; measured count: probes:SHA-775-mtp/round-shares.txt).
    In that trace, prompt 0 at 384 tokens, attention was 0.9% of a 73.3 ms round. That figure is a share only, because
    the run had `cpu_shared: yes`, and the context there is short, so each selection is short. At 4K the round would
    hold 65 launches at today's full-width time. 65 × 42 µs is about 2.7 ms, or about 4% of the round (unverified
    arithmetic from the 2026-12-01 graph time). Each row has its own selection, so rows cannot share an MMA tile and
    still give the one-row kernel's bits; one launch over all rows can (see open questions).
12. **The tensor-core kernel's numeric floor (SHA-1315, accepted as risk by Shawn on 2026-12-30).** `verify` and the GB10
    tests scale each error by the case's own largest reference output (tolerance 1/64). A case whose whole output is a
    difference FP32 or FP16 cannot hold therefore fails, and no fix was made for two such cases from codex-review cycle 3 (PR #247), both
    predicted by the reviewer and not run:
    - A weight e^-28 below the row's largest underflows FP16 even after P's 2^15 scaling (fp:b0dc6b5512c2): query 1,
      key 1.75 with value 0 and key 0 with value 256, every gate 0. Attention gives 256 e^-28 / (1 + e^-28) = 1.77e-10, and
      the zero gate's sigmoid of 1/2 makes the reference output 8.85e-11.
    - The QK dot product is summed in FP32 by `mma.sync`. An accumulator at 4096 drops terms of 3/16384 that a later
      block's -4096 would have exposed (fp:93bb700c0da6), reference about 0.01. Main's PR #82 kernel also sums in FP32
      and would likely fail it too (unverified inference).

    What the review cycles did fix, each with a GB10 test (code: `tests/flash_next.rs`, measured:
    probes:SHA-1315-qsa-decode-tc/logs/cycle2-tests.log): partial stores past a group of fewer than 8 heads;
    P as hi + lo FP16 parts (near-equal weights, 2.9e-3); P scaled by 2^15 (a weight e^-18 below the max, 1.3e-3);
    scores kept in the natural domain and only differences converted, with a cubic Taylor step under 2^-7 because
    `ex2.approx` is one FP32 spacing off just below 1 (close scores at an offset: 3.1e-2 before the Taylor step, 9.1e-13
    after); a non-finite output fails the tests. Any later change that tightens the numerics should test against a
    tolerance on the value scale, not only the case's own maximum.

## Tried, and what happened

### In sparkforge

| change | kernel | result | How known |
|---|---|---|---|
| Indexer select as an 8-bit radix select straight over all scores | `qsa_index_select` | 172.5 µs at 262K with keys in L2 | measured: PR #32 |
| Threshold search over 256 sorted samples (counting and compacting candidates in one pass), then an exact radix select of 512 in shared memory and a sort, 8-bit radix select kept as the fallback | `qsa_index_select` | 67.9–71.5 µs (L2) / 115.0 µs (DRAM) at 262K in PR #32; 130.9–152.6 µs in today's DRAM bench | measured: PR #32, probes:runs/progression.md |
| First threshold guess aimed at 3 × 512 candidates | `qsa_index_select` | no second gather pass on the rebased data | measured: SHA-771 completion comment |
| Score CTAs at 2 per SM (96), the last CTA to finish selects; ties go to the lower group id, NaN ranks first | `qsa_index_select` | adopted; selection exact at contexts 1, 5, 2,051, 32K and 262K with planted ties | code: `plan_qsa_indexer`, `src/qsa.rs`; measured: verify runs |
| One CTA per query head, block-wide reduction and two `expf` per selected position | `qsa_sparse_attention` | 937 µs isolated, 1,954 µs in the graph, 23.5 ms per step; decode 17.5 tok/s from 2K on | measured: SHA-915 runs |
| 32 lane groups per head, two keys per step, 16-byte FP8 loads, selection staged in shared memory (an `atomicMin` finds the first -1), deterministic merge | `qsa_sparse_attention` | 32.8 µs isolated, 42.0 µs in the graph, 0.50 ms per step; decode 28.81 / 28.65 tok/s at 4K / 32K | measured: PR #82 (merged, `71ae378`) |
| Byte path (one thread per dimension) for a head_dim whose lane groups do not tile a warp, or K/V not 16-byte aligned | `qsa_sparse_attention` | head_dim 96 passes at 5.27e-3; the cycle-1 kernel faulted with `CUDA_ERROR_MISALIGNED_ADDRESS` on K/V one byte off. Decode buffers are 256-byte aligned, so decode takes the vector path | measured: probes:runs/2026-12-02-SHA-915-cycle2-*; code: PR #82 |
| Tensor cores (SHA-1315 E1, standalone): one CTA of 128 threads per (128-slot split, KV head, row); the 12 query heads of a KV head on the rows of an m16 tile; QK on BF16 `mma.sync` (E4M3 → BF16 exact), PV on FP16 (P rounded to FP16); last CTA merges the splits in order | `qsa_tc` prototype | same error as main's kernel on verify's 4 cases; rows bit for bit whatever the launch's row count. First form: 50.5 µs cold for one row, 86.7 µs for five rows in one launch (main: 48.8 and 210.6 for five launches) | measured: probes:SHA-1315-qsa-decode-tc/out-r2.txt |
| …list scan with every load issued before any is tested, limited to the split's own slots | `qsa_tc` | the scan went from 7.0 to 1.05 µs per CTA (phase stamps); kernel span 40.8 → 34.1 µs | measured: probes:SHA-1315-qsa-decode-tc/out-r3.txt |
| …warp merge as a register exchange in the mma fragment layout, in place of a read-modify-write of `[G][D]` floats in smem | `qsa_tc` | the warp merge went from 12.6 to 1.7 µs: the RMW form put the 8 `g` lanes on one bank (stride 256 floats) and serialised each RMW on the last; kernel span 24.2 µs | measured: probes:SHA-1315-qsa-decode-tc/out-r4.txt |
| …gate lines prefetched into L2 by every CTA (only the last CTA reads the gate) | `qsa_tc` | the merge's summation step 6.4 → 5.4 µs cold. Step-like (K/V cold, activations in L2): one row 23.9 µs, five rows in one launch 43.0 µs, against 45.1 and 194.6 for main's kernel (graph times, 2.3 µs of it the launch) | measured: probes:SHA-1315-qsa-decode-tc/out-r5.txt |
| 64-slot splits (33 per row) in place of 128 | `qsa_tc` | slower at both row counts: one tile per warp shortens the gathers, but the last CTA merges twice the splits (8.4 against 6.4 µs) | measured: probes:SHA-1315-qsa-decode-tc/out-r4.txt, out-r5.txt |
| Tensor-core kernel in the decode graph (SHA-1315, `pdl_entry()` at entry) | `qsa_sparse_attention` | 32.6–33.3 µs added per launch, not the step-like probe's 23.9 µs; decode tok/s unchanged within spread (the trace's 0.12 ms per step is 0.4%) | measured: see Current best |
| …the dependents launched after the key loop (`pdl_wait()` at entry, `pdl_launch_dependents()` after it), so `gemv_qsa_o_proj` does not share the SMs with the loop | `qsa_sparse_attention` | worse: attention 36.5 against 33.3 µs added, o_proj 63.4 against 52.1, the pair 99.9 against 85.4 µs per layer (variant trace CPU-shared); in the verify pass 113.5 against 109.6 µs (both CPU-shared). Sharing the SMs with o_proj is not what holds attention above 23.9 µs; o_proj loses its head start | measured: probes:runs/2026-12-30-SHA-1315-nsys-decode-4k-s2-{branch,late}, probes:runs/2026-12-30-SHA-1315-nsys-mtp4-4k-s2-{branch,late}, variant `0517f01` (not merged) |
| Verify pass attention in one launch of 5 rows (SHA-1315) | `qsa_sparse_attention_rows` | 43.1 against 178.1 µs per layer; with `--token-by-token` ingest, `--mtp 4` output equals plain decode on A/B prompts 0–3 (384 tokens each) | measured: probes:runs/2026-12-30-SHA-1315-tbt-*, probes:SHA-1315-qsa-decode-tc/trace/tbt_eq.py |

### vLLM's b12x selected-position kernel on GB10 (gb10-kernel-lab)

These were measured on spark-5 on vLLM's kernel (`b12x/attention/paged/_selected_forward.py`, b12x 1.5.0), mostly at
prefill shapes (4,096 query rows per chunk), not on sparkforge's. They are the best evidence on GB10 of what helps a
selected-position attention kernel and what does not (measured, lab).

| change | result | source |
|---|---|---|
| Harness at live shapes (24/2 heads, head_dim 256, FP8 K/V): selection pattern (shared groups, independent, random) changes time by under 1%; L2 hit rate 98%; 2 KV warps fastest (1: +25%, 4: +75%) | not bound by locality or DRAM | lab:REPORT.md §9.1 |
| Software pipeline: prefetch tile i+1's K/V into registers before QK(i), resolve positions two tiles ahead in a 3-slot ring | 14.04 → 8.68 ms at 16K (1.62×); barrier stall 6.64 → 2.89, registers 168 → 246 with no occupancy loss (shared memory already capped it at 2 CTAs per SM) | lab:REPORT.md §9.3, §2.3 |
| QK and the online softmax on all 4 warps (8 columns each) instead of warp 0; position lookups issued 2–3 tiles ahead | memory stall 2.81 → 0.60; alone it roughly matched the pipeline, exposing shared-memory pipe pressure | lab:REPORT.md §9.6, §9.9 |
| Swizzle fix: CuTe's stock 128-byte atom applied to bf16 element offsets XORs 32-byte units; `S<3,3,3>` plus odd-chunk-first stores | `ldmatrix` bank conflicts 46.8% → 0.0%; the K/V gather stores, still 51% after the atom change alone, → 4.6–5.0%; with all three fixes 14.04 → 7.31 ms at 16K (1.92×) | lab:REPORT.md §9.7, §9.8 |
| Same fixes on the decode split path | 1 row 48.5 → 49.6 µs, 5 rows 48.4 → 48.0 µs: no gain at 1–5 rows; 20 rows 96.2 → 77.8 µs, 40 rows 191.2 → 147.7 µs | lab:REPORT.md §9.8 |
| TMA (`cp.async.bulk` + mbarrier) per selected row | 0.33× (K and V) and 0.70× (K only) of the pipelined kernel: bulk copies take uniform-register operands, so 32 lanes copying different rows serialise into a loop over lanes. **Rejected** | lab:REPORT.md §9.5 |
| Row-fastest gather mapping (to remove conflicts) | conflicts gone, 28% slower from worse coalescing. **Rejected** | lab:REPORT.md §9.7 |
| Multi-row attention over the union of adjacent rows' selections | adjacent-row Jaccard 0.89–0.91 below position 4,096, 0.44–0.69 above; 1.01× / 0.92× / 0.87× at 4–8K / 8–12K / 12–14.5K. **Rejected** for vLLM's kernel, whose two rows of 12 heads still left a quarter of each MMA tile empty. sparkforge's four-row union without that padding is 2.4× its one-row form ("Prefill") | lab:REPORT.md §10 |
| Shared-memory budget | 42.6 KB per CTA fits 2 per SM; every design had to stay under about 49 KB to keep 2 | lab:REPORT.md §2.3 |

## Prefill: one layer over a 16,384-token chunk

**One layer's attention takes 15.6 ms, so 12 layers take 0.187 s. vLLM's attention kernel alone takes about 62 ms a layer
on a GB10, or 29.4 ms with the lab's fixes** (measured; vLLM from lab:REPORT.md §9, 743 and 353 ms over 12 layers, which leave
out its index and K/V append). The two are not the same input: vLLM's is a real 14,536-token prompt in chunks of 4,096, ours is
`verify`'s random chunk of 16,384 tokens from position 0, whose blocks read 154 groups a token. On the real prompt's
recorded selections the prototype of our attention took 12.9 ms (measured: probes:SHA-757-qsa-prefill/attn-ring.txt).

Cold L2, beside the idle vLLM lane; the 12-layer figure is one layer's time times 12, not a trace of a prefill (measured:
probes:runs/2026-12-28-SHA-757-qsa-prefill-16k-nan).

| kernel | time | what it does |
|---|---:|---|
| `qsa_prefill_prep` | 0.496 ms | K/V append, index queries, compressed keys, rotary table |
| `qsa_prefill_select` | 2.15 ms | the best 512 groups of each token, as one list per 4 tokens |
| `qsa_prefill_attention` | 13.1 ms | query norm and rotation, attention, output gate |
| one layer | 15.6 ms | the three together |

SHA-1457 made the attention write its output in the MXFP8 that `gemm_qsa_o_proj` reads (`qsa_prefill_attention_mx8`): 13.52 ms against 13.35
for the BF16 form, which also needed a 1.30 ms quantizer after it (measured: medians of 3, probes:runs/2026-12-31-SHA-1457-r1-* to `-r3-*`).
See [prefill-gemm.md](prefill-gemm.md), "sparkforge MXFP8".

SHA-1407 moved the attention's `log2(e) / 16` from the query to the FP32 score, as in decode. That costs nothing measurable:
old and new alternated three times took 13.58, 13.52, 13.50 and 13.78, 13.45, 13.46 ms (measured:
probes:SHA-1407-qsa-prefill-checks/time-pair.txt). Alone it took 13.2 ms, and the layer 15.8 (measured:
probes:runs/2026-12-28-SHA-1407-qsa-prefill-16k).

**Do not scale the query before the dot product.** The scaled components are rounded to FP16 again, so products that should
cancel do not, and two keys with equal scores get different weights. On two such keys the old kernel's output was off by 1.04 of
the reference's largest value (measured: probes:SHA-1407-qsa-prefill-checks, bug 9). Random keys have no such ties and did not show it.

- **Four neighbouring tokens share one read of K/V.** One token a block takes 31.4 ms, 2.4 times as long: it reads each K/V
  row for one token, and 12 heads leave 4 of the 16 rows of an MMA tile empty (measured, prototype).
- **The attention is not waiting for memory.** Reading every tile from a few rows in L2 changes nothing. The matrix work alone
  would take 5.5 ms at 124.5 TFLOPS (arithmetic), and the tensor pipe is busy 52% of the time (measured:
  probes:SHA-757-qsa-prefill/ncu/col4.ncu-rep).
- **What is left.** Ignoring every wait between warps gives 11.3 ms against 12.9 (measured, wrong results on purpose). The rest
  of the gap to 5.5 ms is probably dependent instructions inside a warp (unverified).
- **The selection grows with the position.** 16,384 tokens take 2.15 ms from position 0 and 5.2 ms from 16,384 (measured,
  prototype: `index-first.txt`, `index-edges.txt`).

Designs tried, prototypes in probes:SHA-757-qsa-prefill/, 14,536 tokens of the real model's selections, medians of 20:

| attention design | time | how known |
|---|---:|---|
| One token a block | 31.4 ms | measured: `attn-round2.txt` |
| 8 tokens, heads on the MMA rows, 6 warps an SM | 18.5 ms | measured: `attn-round2.txt` |
| 5 tokens, heads on the MMA rows, 3-tile ring | 13.6 ms | measured: `attn-round4.txt` |
| **4 tokens, tokens on the MMA rows, 12 warps an SM (shipped)** | 12.9 ms | measured: `attn-ring.txt` |
| The same with an unsorted union, so warps skip fewer slices | 14.5 ms | measured: `attn-round7.txt` |

**A NaN in V needs a second walk, with its own barriers.** Tokens that share a matrix product share its V, and a zero weight
times NaN is NaN. When an output is NaN the block walks its list again with those bytes as zeros and marks only the outputs that
read one. Initializing the first walk's `mbarrier`s again hung on lists longer than one tile; separate barriers do not (measured:
probes:SHA-757-qsa-prefill/mutants.txt). The cause is probably the missing `mbarrier.inval` or a late arrival (unverified).

`verify` fails on 12 of 13 deliberately broken versions of these kernels (measured: probes:SHA-1407-qsa-prefill-checks/bugs.txt).
The other one reads unwritten positions after the chunk; the second walk keeps their NaN out of the outputs, so it costs time but gives no wrong value.

**A key code two steps from the f64 reference can be correct.** The device forms norms in FP32. A norm next to a BF16 rounding
tie can round the other way than in f64, and where the rotation's two products nearly cancel that moves the E4M3 code by more
than one step. `verify` accepts such a code only if a tie gives exactly that value. On 23 seeds of 16,384 tokens, 13 had one
or two in some row (measured: probes:SHA-1407-qsa-prefill-checks/seeds.txt).

## Published, not yet tried on GB10

Looked up 2026-12-02 in the FlashInfer, vLLM and SGLang repositories and in TensorFold's source, and again on
2026-12-10 for FlashInfer v0.7.7 (SHA-1194); each PR's title, date and numbers were read from the PR that day. Numbers
are the authors'. Each is an idea to re-derive for 48 SMs, not a setting to copy. **No published QSA decode kernel
targets FP8 K/V on sm_121**: FlashInfer's QSA API runs FP8 and BF16 caches on SM80–SM90 only, and lists its NVFP4 Cake
targets as cc 10.0, 10.3, 10.7 and 12.0, without 12.1 (FlashInfer PR #9474, merged 2026-11-16). Re-checked against
v0.7.7 (published 2026-12-10): its SM120 sparse work is MLA geometry (#9356, #9439, rows below) and its QSA indexer is
SM107-only (#9589, row below); still no sm_121 QSA decode kernel. **Superseded 2026-12-30:** FlashInfer PR #10402
(merged 2026-12-09) runs its default QSA sparse paged attention, FP8 cache included, on SM120 and SM121 (row below),
with no GB10 timing published.

| technique | source, license, date | reported result | what it would test here |
|---|---|---|---|
| SM121-only Triton QSA decode kernel: the 12 query heads of a KV head in one CTA, BF16 tensor-core QK and PV with FP32 online-softmax state, long selections split across CTAs, and the last split merging in a fixed order and resetting its counter in the same launch (graph-safe) | SGLang PR #36845, Apache-2.0, merged 2026-08-30 | The kernel is routed only on SM121; its authors report 2.07× geomean over their one-CTA-per-head Triton kernel, on 15 tensors captured from DGX Spark runs. BF16 K/V, not FP8. They also report FlashInfer's TRT-LLM paged decode silently corrupting long-context decode on SM121 (120K–210K returned token 0) | Exactly SHA-915's two untried proposals. Decision experiment below |
| Gated sparse paged GQA decode over NVFP4 K/V (24/2 heads, head_dim 256, 2,051 selected, 64-token tiles): a fused cooperative form that merges splits in the launch while all CTAs fit at once, else decode + merge; every copy of a tile issued before its compute, 2 stages, L2 evict-first | FlashInfer PR #7345, Apache-2.0, merged 2026-10-25 | RTX PRO 6000 (188 SMs): 12.2 µs per call at 1 row, eager, cold L2; 1.05–1.07× at 32–128 rows. Gated to cc 12.0 | A whole-layer attention near 12 µs is possible on a much wider part; on 48 SMs the co-resident capacity for an in-launch merge is smaller |
| Single-warp, register-resident merge for 2–8 splits, with no shared memory | FlashInfer PR #10119, Apache-2.0, open since 2026-11-29 | A100: merge 1.10–1.21× faster (0.3–0.6 µs) | If sparkforge splits positions across CTAs, the merge is a few µs at batch 1 and worth keeping off shared memory |
| One CTA per (row, KV head, chunk of keys) with all query heads of the KV head on 16 MMA rows, 32-key tiles, `mma.sync` for QK and PV, FP32 online softmax, chunk partials merged in chunk order by a separate merge kernel; a decode form keeps the next tile's loads in flight | TensorFold `202e7e26a` (github.com/ashhart/TensorFold, Apache-2.0), `zig/kernels/cuda/flashnext_attn.cu`, commit `6bc8b2854`, 2026-10-15 | No isolated decode number published. BF16 K/V | Same direction as SGLang's: heads on MMA rows so each K/V row is read once per KV head |
| Load the next tile's key ids and page ids while the current tile computes, so a tile's addresses do not wait on two dependent loads | TensorFold, commit `4523bf008` (2026-11-09), backed out of that change in `0c8d29bd0` (2026-11-13) | No number published | sparkforge stages the whole selection in shared memory once per CTA (PR #82), so only the K/V loads remain on the chain |
| Indexer scores for several query rows from one read of each compressed key (8 rows per CTA) | TensorFold `202e7e26a`, `flashnext_qsa_tile.cuh`; SGLang PR #51242, Apache-2.0, open since 2026-11-18 | SGLang on MI355X (not GB10): draft-extend selection 44–81% faster | The MTP verify step (M = 2..5, SHA-979): one scan of the compressed keys for all rows instead of one per row |
| Fused NVFP4 sparse MLA on SM120: one kernel for query RoPE, attention, inverse output RoPE and FP8 output quantisation (`SparseMLASm120Wrapper.run_mega`), Direct/Merge2/General split plans with the merge inside the launch; IO warps gather KV and requantise V while math warps run QK/softmax/PV | FlashInfer PRs #9356 (prefill) and #9439 (decode mega output), Apache-2.0, merged 2026-11-23/24 | RTX PRO 6000 (188 SMs), warm-L2 CUDA-graph replay, Q = 140 (H = 64, D = 512): fused 1.09–1.37× over the separate-transform pipeline depending on partition and cache (median µs); NVFP4 output values, scales and LSE matched exactly for the same partition; graph replay with poisoned destinations passed | MLA geometry, not Flash Next's QSA — no kernel to port. Idea-level confirmation of the fusion direction SHA-915/PR #82 took (RoPE + attention + merge in one launch, graph-safe), on a much wider part |
| ExpCast: skip the exponential when the probabilities go to FP8 anyway. With `z = (s − row max) × log2(e)` for a score `s`, the E4M3 code of `2^(z+8)` is about `round(clip(8(z + 15) + β, 0, 120))` with β = −0.35, one multiply-add. The factor 2^8 cancels when each row is divided by its sum. Worked by hand: scores 0 and −1 give codes 120 and 108, values 256 and 96, so 0.727 and 0.273 where softmax gives 0.731 and 0.269. Each row is normalised by the sum of its quantised probabilities | VC-Attention, [arXiv 2609.15810](https://arxiv.org/abs/2609.15810), 2026-09-14, revised 2026-11-30, read 2026-12-24; license not checked, idea only | Same byte as exponential plus cast on 79.6% of scores, one code away on the rest. The paper states this for `z` ≥ −14, where E4M3 stays normal (its Figure 10). Below that the gap can be larger: at `z` = −15 the formula gives code 0 and the exact cast gives code 4 (worked by hand). RTX PRO 6000, 4-bit form with the paper's value smoothing: 3.67× over BF16 FlashAttention-4 | Prefill QSA attention (SHA-757), and only if P is FP8 on the tensor cores and the exponential is what limits the kernel. Neither is known. It changes outputs, so it needs an accuracy check on the model, with long rows that hold many scores below `z` = −14. The paper's V-Smooth reorders tokens for non-causal video attention and does not carry over as is |
| Polynomial `2^x` on FMA units for 10–25% of the softmax entries, the hardware exponential for the rest | FlashAttention-4, [arXiv 2603.05451](https://arxiv.org/abs/2603.05451), 2026-03-05, read in part 2026-12-24; the paper says the code is permissively licensed | B200, where the exponential unit does 16 operations per clock per SM. Degree 3 matches the hardware to 1 BF16 ULP on 99% of inputs. It costs registers | Same place and same condition as ExpCast, with a much smaller change to the outputs. Our decode attention calls `expf` twice per score and the dense prefill attention `exp2f` once (code: `src/codegen.rs`); decode attention is latency-bound, so nothing suggests it would gain there |
| Fused QSA top-k block indexer: one kernel produces, per packed query token, the compressed key blocks its sparse attention reads (top 512 blocks, deterministic tie-break on the lower block index, ascending token ids with `-1` padding); no runtime allocations, CUDA-graph safe after one eager warm-up | FlashInfer PR #9589, Apache-2.0, merged 2026-12-02 | SM107 (Rubin) only; no fallback implementation exists — other devices raise. Replaces a vendored multi-kernel Triton + CUDA sequence; validated on Rubin silicon, bitwise deterministic run-to-run | The producer side of QSA on a different generation. Flash Next's indexer is already its own kernel; the row records that FlashInfer's only published QSA producer kernel is SM107-gated, which keeps the sm_121 claim above true |
| Prefill over the union of 16 neighbouring rows, 4-token blocks with a row mask, slices skipped when a warp's rows need none | FlashInfer PR #11323, Apache-2.0, open on 2026-12-26; read 2026-12-27 | RTX PRO 6000: 2.95× its default and 2.52× b12x; 0.71–0.88× when rows share nothing | The same idea as `qsa_prefill_attention`, which uses 4 rows. On GB10, 8 rows were slower in the prototype |
| Prefill with one warp per (row, KV head): 16 tokens on the MMA rows, 8 heads on the columns | SGLang `sparse_gqa_prefill_sm120.cuh`, Apache-2.0; read 2026-12-27 | none quoted | Its tile layout is used in `qsa_prefill_attention`, with attribution |
| The union over an NVFP4 cache | SGLang PR #55960, open on 2026-12-17; read 2026-12-27 | RTX 5090: 3.4–3.9× | Changes the stored cache, so ideas only |
| Skip scoring rows with at most 512 visible groups; scale scores in the scoring kernel | SGLang PR #57017, open on 2026-12-11; read 2026-12-27 | not recorded here | Both are in `qsa_prefill_select` |
| FlashInfer's default QSA sparse paged attention allowed on SM12x unchanged: only SM80 instructions (`cp.async`, BF16 `mma.sync m16n8k16`, `prmt` software E4M3/E2M1 decode). ptxas before CUDA 13.4 miscompiles `cp.async` with an L2 cache policy on SM12x, so those builds use plain `cp.async.cg` | FlashInfer PR #10402, Apache-2.0, merged 2026-12-09; read 2026-12-30 | RTX PRO 6000 (not GB10), NVFP4 cache, 24/2 heads, 2,051 selected, one run, labelled "not a performance claim": 12.1 / 14.2 / 24.5 / 77.7 µs at 1 / 8 / 32 / 128 rows. On GB10 only correctness (46 tests passed) | The first published sm_121 QSA decode path with an FP8 cache, so the "no published kernel" line above no longer holds. It also shows 1 to 8 rows in one launch cost 1.17× of one row there, which is what the verify pass would gain from one launch over its 5 rows. If a SHA-1315 kernel uses `cp.async` with a cache hint, check the CUDA version first (sparkforge builds with NVRTC from CUDA 13.0) |
| Direct (one split) against split + merge for b12x's selected-position attention on GB10: direct FP8 tensor-core attention wins at rows × KV heads ≥ 64 | local-inference-lab/flashinfer PR #616 (b12x fork), license not shown, merged 2026-12-20; read 2026-12-30 | GB10, kv_len 2K–32K, M = 64–128, one KV head: 1.20–1.82× for direct; 1.59–3.36× at 256–1K. The authors' bot review notes no reproducible bench command | sparkforge decode has rows × KV heads = 2, and a 5-row verify has 10, far below 64. So splits across CTAs, as SHA-1315 proposes, are on the side of the threshold where b12x splits too. Ideas only; the license was not checked |
| Split-K selected-position decode that reads the KV pool in place: per-row splits with their own max, sum and accumulator, a log-sum-exp combine, split count `clamp(64 // rows, 1, 8)`, 64-key blocks | SGLang PR #56105, Apache-2.0, open since 2026-12-07; read 2026-12-30 | A100 (not GB10), BF16, 2 KV / 16 Q heads, top-k 2,048, kv 2,048: 50.2 → 34.8 µs at 2 rows. A reviewer measured an RTX 3080 (SM86) at 2K context: 155.4 → 21.1 µs at batch 1 with a CUDA graph | Another data point that splitting positions helps a one-row decode on a small GPU. Its deterministic mode drops to one split, at 99.3 µs on the RTX 3080; sparkforge's fixed-order in-launch merge keeps both the splits and the determinism |
| Split-K sparse decode and target-verify attention reading the KV pool in place, log-sum-exp merge (HIP) | SGLang PR #55190, Apache-2.0, merged 2026-12-09; read 2026-12-30 | MI355X (not NVIDIA): decode and verify layer time "~90-130 us" → "7-27 us" at 1–32 rows; a reviewer's CUDA port on an RTX 3080 read 156 → 10.4 µs at batch 1 | The only published kernel found that names verify rows. Its rows run as separate splits, not shared MMA tiles, the same choice SHA-1315 makes to keep each row's bits |
| SM121 Qwen3.8 sparse decode dispatch widened to TP4/TP8: one CTA per (sequence, KV head), the KV head's query rows on a 16-row tile, the rest masked | SGLang PR #56782, Apache-2.0, merged 2026-12-22; read 2026-12-30 | No timings; GB10 accuracy matched the sparse reference at TP1–TP8 | Confirms heads on a 16-row MMA tile as the SM121 layout (12 of 16 rows used at TP1). No speed number to compare |

## Open questions

- **Why does the tensor-core attention take 33 µs in the decode graph but 23.9 µs in the step-like probe?** Not o_proj
  sharing the SMs (the late-launch variant was slower). Candidates (unverified): K/V lines and the selection list colder
  in the real step than in the probe, and the split merge's last CTA. Decision experiment: the probe's `%globaltimer`
  phase stamps compiled into the generated kernel, read from a 4K decode run. The phase that grows against the probe
  says where to work: the gathers (K/V residency) or the merge.

- **How much does the one verify launch save at 32K?** SHA-1315 built it: at 4K it takes 43.1 against 178.1 µs per
  layer (Current best). Nothing is measured above 4K, where each selection is full width as at 4K but K/V reads come
  from a larger cache. Decision experiment: the MTP node trace of SHA-1315 (`trace/verify_attn.py`) at a 32K prompt,
  branch against the pre-SHA-1315 kernel. It needs a lane stop.
- **Split positions and shared K/V (SHA-915's untried half)** were built in SHA-1315: one CTA per (split, KV head)
  holding the KV head's query heads, 17 splits at 4K, a last-CTA merge in a fixed order. The decode graph time fell
  from 43.5 to 32.6 µs added per launch, not below the 20 µs this question set before PDL; the open question above
  asks where the rest goes.
- **Do the selected rows come from DRAM or L2 in the graph?** The 32.8 µs (warm L2) against 42 µs (graph) gap is
  unexplained. Decision experiment: Nsight Compute on `verify`'s full-width launch (`--launch-skip` past the context-1
  and context-5 cases, as probes:SHA-916-decode-byte-budget/README.md asks), once with `--cache-control all` and once
  with `none`; read `lts__d_sectors_fill_sysmem` and the stall mix.
- **What does decode cost at 128K and 262K with the new kernel?** Unverified projection: the select's isolated
  130.9–152.6 µs at 262K × 12 layers is 1.6–1.8 ms per step, against 0.22 ms at 4K, so decode would fall to about
  27.5–27.7 tok/s at 262K, around vLLM's MTP-off 27.42 at 128K. Decision experiment: `run-sweep.sh` at 131,072 and
  262,144 with a node trace at each, reading `qsa_index_select`'s per-launch time against position. It stops the
  spark-5 lane (ask the user first), and token-by-token prefill took 1,129 s at 32K, so a 262K point took hours. `generate`
  now runs prompts in chunks (SHA-1361), not yet timed on the checkpoint.
- **Can the prefill attention get closer to its 5.5 ms of matrix work?** Waits between warps are at most 1.6 ms of the 12.9
  (measured, prototype). Decision experiment: rebuild `attn.cu` with the MMA accumulators of two tiles interleaved, so that no
  matrix product waits for the previous one, and time it on the recorded selections.
- **Is the indexer select's time in the scan or in the last CTA?** Decision experiment: at 2,051, 32K and 262K, time a
  variant that scores only (no selection) against the full kernel in one session. If the tail dominates up to 32K,
  parallelise the select across CTAs; if the scan dominates at 262K, reshape it toward the streaming probe's best shape
  (see [../gb10.md](../gb10.md#bandwidth-by-access-pattern)).
- **Can the four latency-bound QSA kernels share launches?** 0.84 ms per step across 48 launches at 4K. Candidates
  (unverified, none tried): `qsa_index_prep` and `qsa_qk_norm_rope_kv_append` in the epilogue of `gemv_qsa_in_proj`,
  which produces their inputs; the output gate in `gemv_qsa_o_proj`. Decision experiment: fuse one pair, measure the
  4K step in a trace with and without PDL.
- **Does FP8 K/V without a scale cost accuracy against vLLM's FP8 cache?** Owned by SHA-773 (teacher-forced parity).
  A plan that changes the K/V format needs that result first.
- **How should MTP verify rows (M = 2..5) attend?** Each row has its own selection. The lab's union measurement says
  adjacent prefill rows' selections have a Jaccard similarity of 0.44–0.69 past position 4,096 (a 2-row union is 72–84% useful) and a union kernel lost there
  (lab:REPORT.md §10), but verify rows are consecutive positions, not 4,096-row chunks. Decision experiment: dump the
  selections of 5 consecutive positions at 4K and 32K from a sparkforge run and compute the union's useful fraction
  before choosing per-row or union attention.

## Measuring QSA kernels on GB10

1. `cargo run --release --features cuda -- verify configs/qwen3.8-flash-next-nvfp4.json --bench` on spark-5. The
   attention check covers context 1, context 5, the full 2,051 width with positions past the query, a selection cut by
   -1, and (PR #82) K/V one byte off alignment; its time is the full-width case with K/V warm in L2, so it is optimistic.
   The select check covers contexts 1, 5, 2,051, 32K and 262K with planted ties, reading keys from DRAM after an L2
   eviction that reads; if the eviction buffer cannot be allocated the row still checks but reports no time
   (`openspec/changes/archive/2026-11-30-qsa-select-bench-eviction-oom`).
2. Read the session's Llama `gemv_lm_head` reference and compare the select's 262K time against a same-session base
   only (15% spread across sessions, item 7 above).
3. Save runs with `tools/save-run.sh <ticket> <label> -- verify <config> --bench` from a checkout synced by
   `tools/spark-sync.sh`, and cite the run directory.
4. For context behaviour, use `SHA-774-flash-next-runtime/context-sweep/run-sweep.sh` in sparkforge-probes (it pauses
   and restores the `:8112` lane; ask the user before every stop), then `analyze_trace.py` on the node trace for the
   per-position step curve and per-kernel growth, and `byte_budget.py` for the latency-bound kernel table. Measure
   attention at contexts of 2,051 or more, where its work is fixed; measure the indexer at 32K and 262K, where its scan
   dominates.
5. For Nsight Compute, use `SHA-916-decode-byte-budget/ncu-verify.sh` (privileged container; GB10 has no `dram__`
   counters, so read `lts__d_sectors_fill_sysmem`) and skip to the full-width launch (see open questions).

## Dense decode attention (`attn_decode_split` + `attn_decode_combine`)

The Llama 3.1 8B and Qwen3-30B-A3B paths attend densely over a BF16 cache; Flash Next's decode graph runs the QSA
kernels instead (code: the `qsa_attention` branch of `generate` in `src/codegen.rs`).

- **Design (code: `ATTN` in `src/codegen.rs`, `plan_attn` in `src/plan.rs`):** flash-decoding with one CTA per
  (KV head, split) serving every query head of the GQA group, so each K/V row is read once per split; 8 warps, one
  position per warp at a time, lanes splitting head_dim with scalar 2-byte loads; splits chosen so KV heads × splits
  reaches 2 × 48 SMs, capped at one split per 256 positions; a separate `attn_decode_combine` launch merges the splits.
- **Speed:** at 32K, Llama 3.1 8B (8 × 12 CTAs) 583.3 µs, 230 GB/s (88% of 262.6), and Qwen3-30B-A3B (4 × 24 CTAs)
  294.8 µs, 228 GB/s (87%), at main `835712a` in sessions whose `gemv_lm_head` read 235 GB/s (Llama run) and 239 GB/s (Qwen3-30B-A3B run) (measured:
  probes:runs/2026-12-01-SHA-baseline-main-835712a-llama-3.1-8b and `-qwen3-30b-a3b`). An earlier session measured 603
  µs, 223 GB/s for Llama (measured: `docs/kernels.md` Part 4, 2026-11-20). Unlike QSA, this kernel streams 134 MB
  (Llama) per launch at 32K and is DRAM-bound.
- **Limits:** at GQA group 8 the split kernel uses exactly 128 registers, the `__launch_bounds__(256, 2)` cap, so group
  16 would spill (measured: ptxas output in `docs/kernels.md` Part 4).
- **Open work (SHA-749, status Later, re-scoped to QSA):** 16-byte loads through a `cp.async` ring shared by the group,
  device-side split counts, and a last-CTA merge in the split kernel that removes the combine launch. None is built.
  A plan that relies on the survey's "about 8× more load instructions than needed" diagnosis (SHA-749 description)
  should first measure load instructions with Nsight Compute at 8K: that diagnosis is unverified on GB10.
