<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# Model history: how the first three models were brought in

Last checked: 2026-12-02 (sparkforge `bcc88bb`). Labels and source names are defined in [README.md](README.md); the op
classes named here are described in [op-catalog.md](op-catalog.md).

sparkforge has taken three models onto GB10 so far: Llama 3.1 8B (BF16), Qwen3-30B-A3B (BF16, and NVFP4 as a planning
override) and Qwen3.8 Flash Next (`qwen4_exp`: NVFP4 experts, MXFP8 projections, hybrid Gated DeltaNet and QSA
attention, HyperConnection, PLE n-gram embeddings, MoE with 512 experts, top 10 plus a shared expert, and an MTP
layer). This page records the order, what each model needed that did not exist, what went wrong and how it was found,
and the end-to-end numbers at each stage. An agent onboarding the next model should read "Lessons" first.

## Summary

| model | first commit | how far it got | best number on GB10 | How known |
|---|---|---|---|---|
| Llama 3.1 8B, BF16 | PR #1 (2026-11-20), config shipped with the imported baseline | loaded from a real checkpoint, decoded end to end, prefilled with GEMMs | 15.5 / 15.0 / 12.1 tok/s at 1K / 4K / 32K against a planner ceiling of 15.5 / 15.1 / 12.2 | measured: PR #26 |
| Qwen3-30B-A3B, BF16 | PR #1, config shipped with the baseline | every kernel generated and verified; never loaded or decoded end to end | 24.4 tok/s at 32K, a sum of isolated kernel times (planner ceiling 25.3) | measured: probes:runs/2026-12-01-SHA-baseline-main-835712a-* via `runs/progression.md` |
| Qwen3-30B-A3B, `--format nvfp4` | PR #20 (SHA-756) | kernels generated and verified; no NVFP4 checkpoint loaded | 39.4 tok/s, summed kernel times (planner 43.5) | measured: PR #20 |
| Qwen3.8 Flash Next, NVFP4 + MXFP8 | PR #9 (SHA-766, 2026-11-20) | runs end to end at batch 1 with greedy and temperature decode; prefill not built | 17.42 tok/s at 4K at `d73117e` on the SHA-774 branch; 28.81 with the QSA attention rewrite (PR #82); 29.88 with PDL on top; 31.6 on `main` at `28d236a` | measured: SHA-774 comment, SHA-915 comment, `docs/performance.md` §1 |

Qwen3-30B-A3B stops short because the dense binding refuses MoE and non-BF16 checkpoints (code: `src/weights.rs`,
`bind`), and because its per-head q/k RMSNorm is not generated, so `sparkforge gaps configs/qwen3-30b-a3b.json` still
prints a `flagged` record saying decode output is wrong until it is (code: the `gaps` output at `bcc88bb`; the work is
SHA-747, status Soon).

## Stage 0: the imported baseline (PR #1, SHA-743, 2026-11-20)

The starter brought the HF config parser, the planner (decode GEMV grids, prefill tiles, flash-decoding splits, the
memory budget and roofline), CUDA codegen with every shape `constexpr`, and NVRTC loading. Llama 3.1 8B and
Qwen3-30B-A3B were its two example configs (code: `git show --stat 1545930`). The same PR added `sparkforge verify`:
every generated kernel runs on random BF16 inputs against an f64 CPU reference at a tolerance of 1/64, with optional
timing that rotates weights out of L2.

- **RoPE was wrong at large positions, and the f64 check found it.** Under `--use_fast_math`, `sincosf` becomes the
  approximate `__sincosf`, which lost accuracy at large angles: error 0.55 at position 131,071. The fix moved
  `inv_freq` into a host-computed constant table using HF's f32 formula and computed sin and cos in double, for an
  error of about 3.8e-3 at every position at a cost of about 2 µs per call (measured: PR #1 commit message,
  `1545930`). SHA-747 keeps that precise sin/cos as a requirement for the fused q/k-norm kernel (Linear SHA-747).
- **Configs the planner could not plan correctly became errors.** Other `rope_scaling` types, MLA, per-channel
  GPTQ/AWQ, ModelOpt algorithms other than NVFP4 and unknown `quant_method` values fail at parse time; Qwen3's q/k norm
  and q/k/v bias are flagged in plan notes (code: PR #1 commit message; the current list is in `README.md`, "Not
  supported yet").
- First GB10 numbers: every kernel passed at 3.8e-3 or less on both models, and the BF16 GEMV read the 1.05 GB Llama
  `lm_head` at 245–251 GB/s (measured: PR #1).

## Llama 3.1 8B: the dense path, end to end (2026-11-20 to 2026-11-28)

Llama was the proving ground: a model with an easy HF reference on which to build the loader, the CPU reference and
the runtime that Flash Next would reuse. SHA-755 was re-scoped on 2026-11-20 as the runtime proving ground for
SHA-774 (Linear SHA-755 comment).

| step | ticket, PR | what it needed that did not exist | result on GB10 |
|---|---|---|---|
| Weight loader | SHA-745, PR #4 | reading a safetensors checkpoint at all; every earlier check ran on random weights | 13.98 GiB in 10.3–10.8 s, 6.3 s warm; GEMVs on real weights match f64 at 3.5e-3 to 3.8e-3 (measured: PR #4) |
| Loader hardening | SHA-765, 787, 788, 789; PRs #13–#16 | one admission lock per user, one pinned checkpoint generation, safe metadata opens | `verify-weights` still passes, GEMVs at 235–243 GB/s (measured: PRs #13, #15) |
| CPU reference | SHA-746, PR #25 | a check that kernels are wired together (layouts, residual adds, KV indexing, GQA), not just correct alone | 2-layer step matches at every layer boundary (code: `src/reference.rs`; archived change `2026-11-26-add-cpu-reference`) |
| Runtime | SHA-755, PR #26 | `generate`, one CUDA graph per step, `embed_gather`, `argmax_advance`, position read from device memory | 15.5 / 15.0 / 12.1 tok/s at 1K / 4K / 32K; first 24 steps within 1/64 of the reference on real weights, worst 1.37e-2 (measured: PR #26, Linear SHA-755 comment) |
| Prefill | SHA-751 PR #27, SHA-828 PR #28 | BF16 `mma.sync` GEMMs and causal prefill attention | 4,176 tok/s at 2,048 tokens (490 ms to first token) (measured: `docs/performance.md` §6) |

What went wrong, and how it was found:

- **Zero-copy weights were slower than copies.** GB10 reports ATS addressing, so the first loader let kernels read the
  memory-mapped file in place. First touch ran at about 0.3 GB/s (about 3.3 µs per 4 KB page) and warm reads at
  160–161 GB/s, against 225–252 GB/s from device memory; copying straight out of the mapping took 40.5–41.8 s and
  `MADV_SEQUENTIAL` made it worse (47.9 s). The ticket's "no host-to-device copies" outcome was dropped and the loader
  copies with positioned reads behind a `MemAvailable` minus 4 GiB guard (measured: PR #4, Linear SHA-745 comments).
- **Checkpoint hashing without CPU acceleration cost seconds.** `sha2` without its `asm` feature hashed at 0.57 GB/s
  on GB10 and 2.14 GB/s with it; without it an 8B load from a cache was about 11 s slower (measured: PR #15,
  probes:SHA-788-weight-loader-follow-ups/shabench/README.md).
- **The loader's admission spec did not converge under review.** Each codex-review cycle on PR #21 found another gap
  in the step-by-step upgrade scenario; the fix was one rule for both directions (disable every way to start the old
  version, then wait for its invocations to exit) and retiring every loader older than SHA-765 instead of detecting
  old locks at run time, which SHA-788 had tried and removed (code: archived changes
  `2026-11-26-one-loader-cutover-rule`, `2026-11-26-retire-pre-sha765-loaders`).
- **The per-element error metric failed a correct decode step.** Both sides round every op to BF16, and a residual add
  that cancels to near zero turns one ulp into a large relative error (4.4e-2 at layer 0 up to 4.2e-1 at the logits).
  Measured against the tensor's scale, the same run gave 2.9e-3 to 6.6e-3, while three injected wiring bugs gave 0.6
  to 3.9. The layer-boundary metric became max|gpu − ref| / max|ref|. The same change made `rmsnorm` round `x · r`
  before the weight multiply, as HF does (measured: archived change `2026-11-26-add-cpu-reference`, proposal).
- **The planner's ceiling held.** Measured decode is within 1% of the ceiling at every context, and summed isolated
  kernel times predicted 15.5 / 15.6 / 12.2 (measured: PR #26). Inference (unverified): on a dense BF16 model whose
  GEMVs already read about 90% of the 273 GB/s spec, the summed-kernel estimate is a usable end-to-end predictor;
  Flash Next shows where it is not (below).

## Qwen3-30B-A3B: MoE kernels without a model run (2026-11-25 to 2026-11-30)

The baseline planned Qwen3-30B-A3B's BF16 experts as one GEMV launch per expert, and its router's logits fed nothing
(archived change `2026-11-28-add-moe-decode`, proposal). Two tickets gave it real MoE kernels:

- **NVFP4 GEMVs, SHA-756 (PR #20, 2026-11-25).** The `--format nvfp4` plan (5.40 GB per token, ceiling 43.5 tok/s)
  could not run before this. Afterwards Qwen3 gate/up read 240–242 GB/s and the per-token estimate was 39.4 tok/s, of
  which the BF16 `lm_head` is 2.6 ms (measured: PR #20).
- **Router top-k and the fused BF16 layer, SHA-758 (PR #34, 2026-11-28).** `moe_router` ranks experts on the GPU, and
  the `Bf16Fused` path runs the layer in three launches: 324.8 µs at 234 GB/s, and the 32K estimate went from 23.6 to
  24.3 tok/s (measured: PR #34). Whether to renormalize the top-k weights was settled by reading the serving engine's
  model code, and the config gained `"norm_topk_prob": true` as on the Hub (code: archived change
  `2026-11-28-add-moe-decode`).

What went wrong, and how it was found:

- **Random expert draws were served partly from L2.** Timing grouped GEMVs on random draws from one expert table let
  L2 hold the last experts read: Flash Next gate/up read 219 GB/s over all 512 experts, 245 over 128 and 342 over 32,
  and Qwen3's 128-expert numbers were inflated by up to 10%. The bench now times banks of the whole table with at least
  3 × L2 between two reads of one copy (measured: PR #20).
- **A single repeated expert was cache-assisted.** PR #45 moved the MoE layer bench to DRAM-rotated weight sets. With a
  4-expert top-1 variant, main's repeated-expert timing read 37.4 µs against 50.5 µs for the rotated (still L2-resident) sets, so the old figure had
  been helped by L2 (measured: PR #45). Rows before and after PR #45 are not comparable (`docs/performance.md` §7).

Qwen3-30B-A3B's estimates since then: 24.4 tok/s BF16 at 32K and a 335.0 µs MoE layer at `835712a` (measured:
probes:runs/2026-12-01-SHA-baseline-main-835712a-*, summarized in `runs/progression.md`). Its value to the project has
been as a second MoE shape for every MoE change: most MoE PRs from #39 to #54 report its Qwen3 BF16 layer alongside
Flash Next (PR #44 reports only the F9 layer) (measured: `runs/pr-bench-lines.md`).

## Qwen3.8 Flash Next: config to runtime (2026-11-20 to 2026-12-01)

Flash Next needed almost everything: a new config layout, a mixed-format loader, seven new kernel families and a new
runtime. The order below is the merge order.

### 1. Parse and plan (SHA-766, PR #9; SHA-783, PR #10; SHA-785, PR #17)

`src/config.rs` rejected the checkpoint at parse time: it had no `text_config` nesting, bailed on ModelOpt
`MIXED_PRECISION`, and had no notion of the hybrid layout. PR #9 parsed the per-layer schedule (36 GDN and 12 QSA
layers), the HyperConnection, PLE, partial interleaved mRoPE and MTP parameters, mapped `MIXED_PRECISION` modules to
NVFP4, weight-only NVFP4 or MXFP8 with everything else BF16, and planned the model as 34 op classes instead of about
900 per-layer instances. The plan's 7.338 GB of context-free decode reads per token and 105.4 GB resident matched the
checkpoint's safetensors headers within 1% (code: archived change `2026-11-20-add-qwen4-exp-config`; measured: PR #9,
`tests/flash_next.rs`). Every Flash Next ticket after this measured itself against that budget.

- **What went wrong:** formats were found by matching `quantized_layers` paths against name patterns, and that drew new
  edge cases in every review round of PRs #9 and #10. SHA-785 replaced it with a table of the checkpoint's own module
  paths: each format-map entry applies to the modules at or under its path, and an entry that covers nothing is
  reported as unused (code: commit `45bc70a`, `src/modules.rs`).

### 2. Check and load the checkpoint (SHA-767 PR #18, SHA-791 PR #19, SHA-792 PR #59)

- `sparkforge weights` checks every tensor of the checkpoint (301,593 in the reference snapshot) for name, dtype and
  shape against the format its module is priced at (code: commit `a7a1f12`; count from `README.md`).
- `load-weights` repacks the NVFP4 experts into the tile layout the decode GEMV reads (`src/repack.rs`, re-derived from
  FlashInfer and checked against bytes FlashInfer produced) and keeps the 28.80 GB PLE table resident or on disk.
  76.60 GB copied in 16.62 s with PLE on disk, 105.40 GB in 46.33 s resident (measured: PR #19; code: archived change
  `2026-11-22-load-hybrid-weights`).
- **What went wrong:** disk-mode PLE reads issued one at a time took about 1.86 ms per token for 16 uncached rows,
  against 39 µs cached (measured: PR #19), too slow to sit in front of a decode step. SHA-792 batched them with
  io_uring (PR #59).

### 3. The decode kernels, milestone M2 (2026-11-25 to 2026-11-30)

| kernel family | ticket, PR | first result on GB10 | op classes after |
|---|---|---|---|
| NVFP4 GEMV, dense and grouped experts | SHA-756, PR #20 | expert gate/up 220–221 GB/s against a 225 bar, accepted as a known miss | – |
| MXFP8 GEMV with fused GDN and QSA input projections | SHA-768, PR #31 | `gemv_gdn_in_proj` 244 GB/s | 28 (from 34) |
| QSA indexer (`qsa_index_prep`, `qsa_index_select`) | SHA-771, PR #32 | select 115.0 µs at 262K with keys in DRAM | – |
| HyperConnection mixer (down, up) | SHA-769, PR #33 | `hc_mixer` 60.9–61.9 µs against 61.9 | 26 |
| MoE router and composed layer | SHA-758, PR #34 | 161.7 µs, 7 launches | – |
| MoE F9 (`moe_mixed_gate_up`, `moe_mixed_down`) | SHA-842, PR #39 | 142.1–148.3 µs, 3 launches | – |
| Gated DeltaNet conv epilogue and recurrence | SHA-770, PR #38 | 28.0–28.4 µs against 35 | 24 |

How known: measured, PR bodies as quoted in probes:runs/pr-bench-lines.md; op-class counts are code (the proposals of
archived changes `2026-11-28-add-mxfp8-gemv` "6 fewer", `2026-11-28-add-hyperconnection` "28 to 26",
`2026-11-29-add-gdn-decode` "26 to 24"). A dash means the change did not state a count.

Each kernel ticket had unknowns about the model's math that the config does not answer. Each was settled by reading
the serving stack's reference code, not by guessing: the router's softmax and renormalization (vLLM's `qwen4_exp` and
`qwen3_next`), the scaled-SiLU divisor in the HyperConnection (`hc_count`, 4), the GDN output gate (`sigmoid(z)`, not
`silu(z)`) and its gating formula, and the indexer's compression, scoring and key cache dtype (b12x 1.5.0's oracles).
The indexer one changed the plan: the planner had assumed FP8 indexer keys, the kernel contract requires BF16, and the
32K budget rose from 7.375 to 7.388 GB per token (code: the proposals of archived changes `2026-11-28-add-moe-decode`,
`2026-11-28-add-hyperconnection`, `2026-11-29-add-gdn-decode`, `2026-11-28-add-qsa-indexer`).

What went wrong, and how it was found:

- **An MXFP8 timing was invalid because the scales were all zero.** After review cycle 2 `gemv_gdn_in_proj` reported
  262–263 GB/s, which is near the 262.6 GB/s streaming peak. It had been timed with zero scale bytes, which only take
  the rare tiny-scale path; with real-range scales it read 246–248 (measured: PR #31, `docs/kernels.md` Part 2).
- **Too few rotated copies left the matrix in L2.** Two copies of the 43.5 MB matrix, which is what a 3 × L2 rule
  alone gives, read 270–280 GB/s, above the 273 GB/s spec; 8 or 16 copies settled at 247–264. The MXFP8 bench now
  rotates max(8, ceil(3 × L2 / bytes)) copies (measured: PR #31). Whether the BF16 and NVFP4 dense rotations over-report
  the same way was not checked in that PR.
- **A register increase cost a wave.** Holding four global scales per lane took the NVFP4 gate/up to 68 registers, 3
  blocks of 256 threads per SM and two waves on 48 SMs: 198 GB/s. One scale per tile brought it to 55 registers and
  220–221 GB/s (measured: PR #20).
- **Precision guards cost bandwidth on small GEMVs.** Carrying every MXFP8 chunk in f64 took `gemv_shared_down` from
  187 to 150 GB/s; an f32 path with an f64 fallback and merged cold paths brought it to 183–185 (measured: PR #31).
- **Fast math broke numerics a second and third time.** The MXFP8 GEMV splits each block scale between the weights and
  the chunk sums so nothing overflows or flushes early under `--use_fast_math` (code: archived change
  `2026-11-28-add-mxfp8-gemv`, design decision 3). The GDN recurrence first zeroed a head when a huge q or k overflowed
  FP32 in its norm and wrote NaN into the state for an extreme gate (SHA-860, PR #43), then flushed subnormal halves of
  `dt_bias` under fast math until the gate's two-sum was written in IEEE inline PTX (SHA-880, PR #55). The archived
  change notes that neither overflow trigger occurs in real decode and that the serving fork has both (code: archived
  changes `2026-11-29-harden-gdn-recurrence`, `2026-11-30-keep-gdn-gate-subnormals`).
- **A kernel's check could vanish without failing.** Most checks in `src/verify.rs` returned with no row when the
  kernel lookup failed, so a generated kernel the engine never loaded passed silently; codex-review found it for
  `gdn_recurrence` on PR #38. SHA-857 (PR #62) adds a failing row for every generated kernel no check covered. On
  `835712a` with the `silu_mul` check made to skip its row, verify exited 0 with 50 rows; with the guard it fails
  naming `silu_mul` (measured: probes:runs/2026-12-01-SHA-857-README.md; code: archived change
  `2026-12-01-verify-every-generated-kernel`).
- **Benches changed five times, and old rows stopped being comparable.** The MoE layer bench moved to DRAM-rotated sets in
  PR #45 and the QSA select bench to L2-evicted keys in PR #53; at #53 the base revision read the same as the new
  build under the new bench (151.7–151.8 against 151.6–151.9 µs), so the jump was the bench, not the kernel
  (measured: PR #53, probes:runs/progression.md). SHA-1319 changed the select's eviction from a write to a read, which
  lowered its times at 2,051 and 32K tokens by about 2% and 3% (measured: probes:SHA-1319-select-flush/README.md).
  SHA-1341 made every rotated row evict L2 before its warm-ups, which raised short rows by up to about 13%
  ([bench-timing.md](bench-timing.md)). SHA-804 made the MoE layer bench rotate over at least 16 expert sets, which raised Flash
  Next's layer from 145.0–148.0 to 167.0–167.3 µs (measured: probes:runs/2026-12-28-SHA-804-*).

### 4. The step runtime (SHA-774, PR #68, merged 2026-12-01)

PR #68 built the decode schedule from the plan and manifest, bound it to 525 launches per step, allocated checked,
aligned arenas, captured the whole step as one CUDA graph with per-step scalars in a device header, staged disk-backed
PLE rows on the host before each replay, and added greedy and Philox Gumbel-max temperature sampling in the graph
(code: PR #68 body). Every kernel it added got a `verify` check, which the SHA-857 guard required (PR #68 body).

- **First full-checkpoint result:** 17.42 / 17.24 / 16.89 tok/s at 4K / 32K / 128K against a 28 tok/s target and the planner's
  31.9 tok/s ceiling (`docs/performance.md` §3, PR #17); the 103-token smoke prompt decoded at 27.36 and produced coherent text (measured: SHA-774 comment,
  probes:SHA-774-flash-next-runtime/README.md §1, sparkforge `d73117e`).
- **How the gap was found.** The smoke prompt was near vLLM's MTP-off rate (27.36 against 28.63), so the loss had to
  depend on context. A sweep gave 26.8 / 24.45 / 21.22 / 17.52 / 17.51 tok/s at 103 / 512 / 1,024 / 2,048 / 4,096
  tokens, flat after 2,048. A node-level Nsight Systems trace showed `qsa_sparse_attention` growing from 1.12 to
  23.5 ms per step, +22.40 of the +22.54 ms total, while every other kernel moved by less than 0.12 ms. It ran one block
  per query head (24 blocks on 48 SMs) and walked the up to 2,051 selected positions one at a time with a block-wide
  reduction per position: 1,954 µs per launch (measured: probes:SHA-774-flash-next-runtime/README.md §3–§4,
  runs/2026-12-01-SHA-774-ctx-sweep-*, runs/2026-12-01-SHA-774-nsys-node-4096).
- **The fix, SHA-915 (open PR #82):** 32 lane groups per block, two keys per step, 16-byte FP8 loads, the selection in
  shared memory and a deterministic merge. 937 → 32.8 µs per launch in `verify --bench`, 42.0 µs in the graph, 0.50 ms
  per step; decode 28.81 / 28.65 tok/s at 4K / 32K against vLLM MTP-off 28.33 / 28.15 (measured:
  probes:SHA-774-flash-next-runtime/README.md §5, runs/2026-12-01-SHA-915-*, Linear SHA-915 comments).
- **NVRTC accepted what nvcc rejected.** The sampler copied a namespace-scope host `constexpr` aggregate in device
  code; NVRTC compiled it, nvcc failed on the emitted module. Found by codex-review (P1) and fixed by building the
  sentinel in device code; the PR then checked the whole emitted module with nvcc for `sm_121a` (code: PR #68 body,
  commit `87e0820`).

## End-to-end decode, stage by stage

| stage | model | commit | 1K | 4K | 32K | 128K | How known |
|---|---|---|---|---|---|---|---|
| Dense runtime | Llama 3.1 8B | PR #26 (`2a91a84`) | 15.5 | 15.0 | 12.1 | – | measured: PR #26 |
| Flash Next runtime | Flash Next | `d73117e` (PR #68 branch) | 21.22 | 17.42 | 17.24 | 16.89 | measured: SHA-774 comment; probes:SHA-774-flash-next-runtime/README.md §1, §4 |
| + QSA attention rewrite | Flash Next | `14be126` (SHA-915, PR #82 open) | – | 28.81 | 28.65 | not re-measured | measured: probes:SHA-774-flash-next-runtime/README.md §5 |
| + PDL | Flash Next | `45811d9` (SHA-948 branch) | – | 29.88 at position 4096 | – | – | measured: `docs/performance.md` §1, probes:SHA-948-pdl |
| `main` after 12-bit storage | Flash Next | `28d236a` | – | 31.6 (2 runs, `cpu_shared: yes` while loading only) | 31.3 (4 runs, same) | 30.5 | measured: probes:SHA-914-final-bench/README.md |
| vLLM + b12x, MTP off, for reference | Flash Next | vLLM `0.1.dev21553+gab86b7073` | – | 28.33 | 28.15 | 27.42 | measured: probes:SHA-774-flash-next-runtime/README.md §3 |

The Flash Next 1K figure is the 1,024-token point of the context sweep. The PDL row's own PDL-off baseline was 29.35
and 29.42, so PDL is worth about 0.5 tok/s, not the 1.1 between rows (`docs/performance.md` §1). Step time at 4K went
57.2 → 34.2 → 33.3 ms (`docs/performance.md` §2). Time to first token was 140 s at 4K after
SHA-915 (measured: same README §5), token by token. `generate` now runs prompts in chunks with prompt kernels (SHA-1361): 2.56 s for a
cold 16K prompt and 21.0 s for 128K at `28d236a` (measured: probes:SHA-914-final-bench/README.md).

## Lessons for the next model

Each lesson names the episode it comes from. Lessons that generalize from one episode are inferences and say so.

1. **Get the plan's byte budget to agree with the checkpoint first.** PR #9 matched the plan against safetensors header
   sums within 1% before any kernel existed, and every later ticket gated on numbers derived from it; SHA-916 later
   found every GEMV's measured bytes within 1% of planned (source: PR #9, `docs/performance.md` §2).
2. **Resolve formats from the checkpoint's module paths, not name patterns.** Pattern matching drew new edge cases in
   every review round until SHA-785 replaced it (source: commit `45bc70a`).
3. **Settle the model's math from the serving stack's reference code and write the answer into the change.** Router
   normalization, the HC divisor, the GDN gate and the indexer key dtype were all open in their tickets; reading the
   reference settled each, and one of them changed the byte budget (source: proposals of the four archived changes
   above).
4. **Assume fast math will break something.** It broke RoPE at large positions (PR #1), forced the MXFP8 scale split
   (PR #31) and flushed subnormals in the GDN gate (PR #55). Give each new kernel an f64 check with crafted extreme
   inputs, and look for transcendental functions and FTZ-sensitive sums in review (source: those PRs; that every new
   kernel needs this is unverified).
5. **Distrust a bench number that is too good.** Three numbers were, for the same reason, data that was not
   representative (two read near or above 262.6 GB/s; the third was a time, 37.4 against 50.5 µs): zero scale bytes (PR #31), too few rotated copies (PR #31), and random draws or one repeated
   expert served from L2 (PRs #20, #45). Time with real-range data, rotate at least max(8, 3 × L2) worth of copies,
   and note any bench change, because it breaks comparison with earlier rows (source: those PRs, `docs/performance.md`
   §7).
6. **A kernel that passes `verify` can still sink the model; run the full model at long context early.** The QSA
   attention kernel was correct and the 103-token smoke prompt was near vLLM, but at 2,048 tokens and beyond it took
   23.5 of 57.2 ms. A context sweep plus a node-level trace found it in one session (source:
   probes:SHA-774-flash-next-runtime/README.md §4). Inference (unverified): a timed `verify` row at the widest
   attended width, written with the kernel and held to a per-step budget, would have shown it before the runtime
   existed. Such a check (`qsa_sparse_attention` at width 2,051, 937 µs on the old kernel) was written for SHA-915 and
   moved into PR #68 (source: Linear SHA-915 comment, PR #68 body).
7. **Prove wiring against a CPU reference before quoting tok/s, and use a scale-relative metric.** The per-element
   metric failed a correct step while three injected wiring bugs scored 0.6 to 3.9 on the scaled one (source: archived
   change `2026-11-26-add-cpu-reference`). Flash Next has no whole-step CPU reference yet (`src/reference.rs` refuses
   hybrid and MoE models); its token parity with the
   serving engine is pending SHA-773, and the one greedy comparison agreed for 12 tokens and then diverged (source:
   probes:SHA-774-flash-next-runtime/README.md §2).
8. **Every generated kernel needs a covering `verify` row, and the guard enforces it.** Before SHA-857 a check could
   disappear and the run still pass (source: probes:runs/2026-12-01-SHA-857-README.md).
9. **Compile the emitted module with nvcc as well as NVRTC.** NVRTC accepted device code that nvcc rejects (source:
   PR #68 body).
10. **Measure the loader before designing around unified memory.** Zero-copy through ATS looked free and was 0.3 GB/s
    on first touch; disk-mode PLE looked cheap and needed io_uring (source: PR #4, PR #19). Inference (unverified):
    any per-token host read on the next model (embedding tables, offloaded experts) will need the same batching.
11. **When a spec scenario keeps drawing new review findings, replace the step list with one rule.** The loader cutover
    scenario gained steps in review cycles 1 and 2, and cycle 3 replaced them with one rule (source: archived change
    `2026-11-26-one-loader-cutover-rule`).
12. **Expect a model to stop short of end to end, and say why in `gaps`.** Qwen3-30B-A3B has every MoE kernel and no
    loaded run, because the dense binding refuses MoE and its q/k norm is not generated; `gaps` reports the second as
    a flagged, informational record (source: `src/weights.rs` `bind`, `sparkforge gaps configs/qwen3-30b-a3b.json`).
    The next model on the bench, Inkling 2 Mini (`configs/inkling-2-mini.json`, added with `gaps` in PR #72), parses
    with its sliding windows, softcaps and looped layers ignored, which `gaps` is meant to expose (source: `README.md`,
    "Not supported yet").
13. **Check the model's math against the reference implementation's own numbers, not against sparkforge's formula.**
    `verify` and the CPU reference took RoPE frequencies from the generator's own function, so nothing checked them
    until SHA-1036 compared them with transformers' and found Llama 3.1's `inv_freq[6]` and `[32]` 1 ulp off (an f32
    `powf` that is not correctly rounded on every host). A patch that adds a RoPE scheme brings a transformers golden
    file and its test with it (`tools/golden/rope_transformers.py`, `tests/rope_golden.rs`) (source: SHA-1036).
