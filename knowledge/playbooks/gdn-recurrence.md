<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# Playbook: Gated DeltaNet at decode (conv1d epilogue and `gdn_recurrence`) and at prefill (`gdn_prefill`)

Last checked: 2027-01-02 (no new search of published work), reconciled with sparkforge `7b36968` for `gdn_prefill_mx8` (SHA-1457, PR #254), `ChunkRunner` and full-prompt checkpoint verification (SHA-1361 PR #215, SHA-1599 PR #264), and `--mtp` / `--drafter` verify-pass usage (SHA-1493 PR #250, SHA-884 PR #258, SHA-1545 PR #265). Earlier updates: 2026-12-30 for the recurrence inside a speculative round (SHA-1493, at sparkforge `e8149f9`; no new search of published work); 2026-12-29 for the verify pass (SHA-1432, at sparkforge `48e8646`) and SHA-775's round trace (sparkforge `410a89b`); 2026-12-27 for the prefill section (SHA-778) and by SHA-775's planning check at sparkforge `8f9d730`
(no GDN kernel changed since `7514697`; published work looked up for MTP rollback, HybridSpec added). The rest: 2026-12-10 (sparkforge `7514697`; published work looked up 2026-12-02 and again for FlashInfer v0.7.7 in
SHA-1194; 2026-12-24, SHA-1318: FlashInfer's two Cake KDA PRs only). Labels and source names are defined in
[../README.md](../README.md); hardware numbers are in
[../gb10.md](../gb10.md).

**Scope:** one decode token through a Gated DeltaNet (GDN) layer of Flash Next after its input projection: the
depthwise causal conv1d and SiLU fused into the epilogue of `gemv_gdn_in_proj`, and `gdn_recurrence` (q and k L2 norms,
the decay and beta gates, the gated delta rule on the FP32 state, the gated RMSNorm). The input projection's GEMV and
`gemv_gdn_out_proj` are in [gemv-m1.md](gemv-m1.md); this page covers them only where they change the recurrence's
cost. Multi-row speculative verify passes run `gdn_recurrence_m<M>` and `gdn_state_fold`, in
[What MTP needs (SHA-775)](#what-mtp-needs-sha-775). The same layer over a prompt chunk is `gdn_prefill` (and `gdn_prefill_mx8`, which folds MXFP8 activation quantization into its output), in
[its own section](#prefill-one-layer-over-a-16384-token-chunk). 36 of Flash Next's 48 layers are GDN layers (code: `layer_types` in `configs/qwen3.8-flash-next-nvfp4.json`).

## The limit

Flash Next's GDN layer has 16 key heads and 48 value heads of 128 (code: `configs/qwen3.8-flash-next-nvfp4.json`).
Its recurrent state is 48 × 128 × 128 FP32 = 3,145,728 bytes (3.15 MB) per layer, read and written once per token,
so a launch moves 6.3 MB and a token 226.5 MB, 3.1% of the step's 7,337 MB (code: `Gdn::state_bytes` in
`src/config.rs`; the 226.5 MB row is in `docs/performance.md` §2). The BF16 conv state is 10,240 channels × 3 inputs
× 2 bytes = 61,440 bytes per layer (code: `conv_state_bytes`), small next to the 43.7 MB projection it rides on.

Counted as read plus write at 262.6 GB/s, the floor is 24.0 µs per launch and 0.86 ms per step. In the decode graph
the kernel runs below that (see "Current best"), so this floor is not the bound that applies there: the step-level
numbers count the state's write bytes, which L2 can absorb. The work is tiny: one CTA per value head does a few
multiply-adds per state element.

## Current best on GB10

Isolated numbers are `verify --bench`, which times 24 rotated states updated in place (75.5 MB, exactly 3 × L2)
(measured: probes:runs/2026-12-01-SHA-baseline-main-835712a-qwen3.8-flash-next-nvfp4/output.txt). Graph numbers are
the node-level trace at position 4096, sparkforge `b5efc54`, no PDL (measured:
probes:runs/2026-12-01-SHA-915-nsys-node-4096, joined with planned bytes in
probes:SHA-916-decode-byte-budget/budget-sha915-4096.md). GB/s counts read plus write bytes; percentages are of
262.6 GB/s.

**Stale since SHA-1341 (2026-12-25):** the `verify --bench` times on this page read 7–8% too fast, because the first timed
launches updated states the warm-ups had just touched. The kernel takes 30.8 µs with the new timer (204 GB/s, 78%), still
under the 35 µs bar (measured: [../bench-timing.md](../bench-timing.md)).

| measurement | time | GB/s (%) | How known |
|---|---|---|---|
| `verify --bench`, merged kernels PR #43 to #55 | 27.6–28.4 µs | 222–228 (85–87%) | measured: PR #43, #49, #55 (probes:runs/pr-bench-lines.md); baseline run 28.4 µs, 222 GB/s |
| Nsight Compute, `verify`'s first launch, cold L2 | 23.4 µs, 3.20 MB read and 3.17 MB written | 273 (104%) | measured: probes:SHA-916-decode-byte-budget/ncu-summary-b5efc54.txt |
| In the graph, 36 launches per step | 20.8 µs per launch, 0.749 ms per step | 303 (115%) | measured: budget table above |
| Ticket bar (SHA-770) | 35 µs | – | – |

`docs/kernels.md` Part 1 lists the recurrence with no open work: "its 303 GB/s in the trace is L2-resident state". The
budget table marks the row "writes hit L2" and puts it 0.08 ms under its 273 GB/s floor (`docs/performance.md` §3).

The fused conv1d epilogue costs no measurable bandwidth: `gemv_gdn_in_proj` read 246–249 GB/s with it against
244–245 GB/s without it (measured: PR #38, recorded in `openspec/changes/archive/2026-11-29-add-gdn-decode/design.md`,
decision 1). Lane 0 of each warp loads its row's 4 taps and 3 stored inputs before the dot product, so their latency
hides under the weight stream (code: `GDN_CONV_PRE` in `src/codegen.rs`).

## What the measurements say

1. **The recurrence is not where the step's time goes.** 0.75 ms of a 34.3 ms step, at or below its byte floor in the
   graph (measured, table above). Taking it to zero would save 2% of the step. The GDN layer's real cost is its
   projections: `gemv_gdn_in_proj` alone is 6.89 ms per step and about 0.90 ms over its floor at 262.6 GB/s
   ([gemv-m1.md](gemv-m1.md)).
2. **Why the graph number beats DRAM is not fully settled.** The sources call the state "L2-resident" (above).
   Inference (unverified): the reads cannot be L2 hits from the previous token, because the 36 layers' state is 113 MB,
   more than four times the 24 MB L2, and a step streams 7.3 GB between two reads of one layer's state. What L2 can
   absorb is the 3.15 MB of writes, which drain to DRAM while the next kernels run. Read bytes alone over the graph's
   20.8 µs come to 151 GB/s. Decision experiment: Nsight Compute with `--graph-profiling node` on a `generate` replay,
   comparing the recurrence's `lts__d_sectors_fill_sysmem` (DRAM reads) with 3.15 MB and its write-back sectors with
   3.17 MB. It matters only for the PDL question in item 5, not for the kernel itself.
3. **One CTA per value head fills each SM once.** 48 CTAs of 16 warps on 48 SMs: 0.50 waves, 33% achieved
   occupancy (67% theoretical), 62 registers, `long_scoreboard` the top stall (measured: ncu summary). Each warp owns
   8 state rows, each lane 4 consecutive key dimensions of each row, and all 8 16-byte loads are issued before any
   arithmetic, so each SM has 64 KB of state loads in flight (code: `GDN_REC_ENTRY` and `GDN_REC_TOKEN` in `src/codegen.rs`; design decision 2).
   The prototype timed 8, 16 and 32 warps per CTA, all within 29.4–30.9 µs; 16 were kept (measured:
   probes:SHA-770-gdn-decode/gdnproto/README.md, PR #38).
4. **Isolated time is the pessimistic number here.** `verify --bench` (27.7 µs, 30.8 with SHA-1341's timer) is slower than a cold Nsight Compute
   launch (23.4 µs) and the graph (20.8 µs). Inference (unverified): back-to-back in-place launches make each launch's
   reads wait behind the previous launch's write drain, which in the graph overlaps the next GEMV instead. This is the
   reverse of the large GEMVs, where `verify --bench` reads faster than the graph ([gemv-m1.md](gemv-m1.md), item 1).
5. **With PDL, the recurrence is charged for its successor's prefetch.** On the SHA-948 branch, `gemv_gdn_out_proj`
   prefetches its weight rows into L2 before its `griddepcontrol.wait`. The recurrence's critical-path time rose from
   698 to 1,297 µs per step (+0.60 ms) while `gemv_gdn_out_proj`'s fell 0.30 ms (measured:
   probes:SHA-948-pdl/README.md, probes:SHA-948-pdl/pdl-trace-4096.txt). The step still fell 0.56 ms overall. Inference
   (unverified, SHA-948 comment): the early weight stream competes with the recurrence's state traffic.
6. **Rank the GDN window, not the kernel.** Windowed over the base PDL trace, the chain `gemv_gdn_in_proj >
   gdn_recurrence > gemv_gdn_out_proj > gemv_hc_down_inject > gemv_hc_up` (27 per step) moves 2,216 MB at 233 GB/s,
   64 µs per step over plan at 235 GB/s, and the one-row HC down change moved it by −4.3 µs (measured:
   probes:SHA-977-window-ranking/README.md, `sha941-base-vs-onerow3.txt`). That is above the isolated 215 GB/s of `gemv_gdn_out_proj` in Nsight Compute (the 208 in the same table is
   `gemv_qsa_o_proj`, outside this window; `gemv_gdn_in_proj` was not in that run), so overlap buys this window about 10% (inference, unverified, in
   probes:SHA-941-hc-down/README.md, ncu section). It is not where the step
   is losing time; the MoE window is ([moe-grouped-gemv.md](moe-grouped-gemv.md), item 4).
7. **Accuracy holds over long runs.** Over 1,000 steps the FP32 state drifts from an f64 reference by 1.1e-6 of its
   largest value; the output error, 8.6e-3, is BF16 rounding of `o` where the f32 and f64 values straddle a rounding
   boundary, bounded near 1.2e-2 against the 1/64 tolerance (measured: `docs/kernels.md` Part 4; the bound is
   design decision 5). The delta rule is a contraction (decay below 1, beta in (0, 1), unit key), so errors do not grow
   (unverified argument from the design, consistent with the drift measurements at 1, 10, 100 and 1,000 steps in the
   baseline run).

## Tried, and what happened

| change | result | How known |
|---|---|---|
| Standalone prototype, 8, 16 and 32 warps per CTA | all within 29.4–30.9 µs; 16 warps kept | measured: probes:SHA-770-gdn-decode/gdnproto/README.md, PR #38 |
| First generated kernel: one CTA per value head, state slice in registers, evict-first loads (`__ldcs`) and stores (`__stcs`) | 28.0–28.4 µs | measured: PR #38; code: `GDN_REC_ENTRY`, `GDN_REC_TOKEN` |
| Decay the state before the `h k` reduction, as the fork does; `o` reduced from the updated state | 27.4–27.5 µs, and a 2^126 state under a strong decay stays finite (reducing the undecayed state overflowed FP32) | measured: PR #38 (codex-review finding P2) |
| q and k L2 norms and the gated norm's sum of squares rescaled by exact powers of two when a warp's largest value reaches 2^57 | 27.8 µs (226–227 GB/s), no time cost; a 2^64 q or k no longer zeroes the head, a 2^80 state still normalizes. Registers 74 → 62, no spills | measured: PR #43 (SHA-860); the 74 is the final SHA-770 kernel per `openspec/changes/archive/2026-11-29-add-gdn-decode/design.md` (PR #38's bench lines say 64, the prototype's count); `openspec/changes/archive/2026-11-29-harden-gdn-recurrence` |
| Decay gate formed as `-exp(A_log + log softplus(x))` from an exact two-sum of `a + dt_bias` (halves, low part, side at ±20 decided from the exact sum), instead of the fork's product `-exp(A_log) softplus(a + dt_bias)` | finite wherever the true gate is: A_log = 128 with a = −128 no longer writes NaN into the state; `a = −inf` gives decay 1 instead of NaN | measured: PR #43, PR #49 (27.6–28.2 µs); code: `GDN_GATE`, `GDN_REC_TOKEN` |
| Gate halves and two-sum in IEEE inline PTX (`add.rn.f32`, no `.ftz`), so a BF16 `dt_bias` below 2^-125 survives `--use_fast_math` | 28.1 µs (224 GB/s), timing unchanged within session noise | measured: PR #55 (SHA-880); `openspec/changes/archive/2026-11-30-keep-gdn-gate-subnormals` |
| `verify` hardening: second-slot destinations pre-filled with a NaN sentinel, nine crafted single steps each run into a second slot and then in place | catches a kernel that skips stores; no kernel change | code: `src/verify.rs`; `openspec/changes/archive/2026-11-30-tighten-gdn-recurrence-checks` |
| Separate `state_in` / `state_out` (and `conv_in` / `conv_out`) pointers, so a step can write a second slot and keep the previous state for MTP rollback | built and verified both ways; SHA-775 used both for snapshot rollback, and since SHA-1493 `gemv_gdn_in_proj_m<M>` still writes per-row conv slots via `conv_in` / `conv_out` while `gdn_recurrence_m<M>` updates one state in place | code: `src/codegen.rs` `GDN_REC_ARGS`, `GDN_IN_PROJ_ARGS`; `src/engine/verify_pass.rs` |
| PDL phase 2 on the decode graph (`gemv_gdn_out_proj` prefetches before its wait) | recurrence +0.60 ms critical path, step −0.56 ms overall | measured: probes:SHA-948-pdl/README.md |
| One launch for a verify pass's M tokens, log and fold (`gdn_recurrence_m<M>`, SHA-1432) | **Built.** One launch, µs: 37.0, 39.9, 43.1, 46.7, 49.8, 53.2 and 56.9 at M = 2 to 8, against 31.0 for each of the M one-token launches it replaces (medians of three runs, spark-5, CUDA 13.0). Rows, and the state after every accepted count from 0 to M, have the bits of one-token launches, on random tokens and 9 crafted ones; a kernel that drops a log entry or folds one too many fails. Timed alone; the next row has it in a round | measured: probes:runs/2026-12-29-SHA-1432-r{1,2,5}-{main,wide}; code: `src/codegen.rs`, `plan_gdn_width` in `src/plan.rs` |
| The same launch in `generate --mtp` and `generate --drafter`'s verify pass (SHA-1493, PR #250; shared by SHA-884 PR #258 and `--drafts auto` SHA-1545 PR #265) | **Shipped.** 36 launches per pass instead of 180 at k = 4 (`state_select` copies no GDN state); 52.39 to 55.26 tok/s at 4 drafts on the 8 fleet prompts, 61.00 to 57.86 ms a round (pooled, saving 3.1 ms/round), 2.98 to 3.46 ms shorter on every prompt, same ids. The arena went from 0.71 to 0.20 GiB | measured: the newest probes:runs/ directory of each of SHA-1493-tbt-before-p0 to -p7 and -tbt-after-p0 to -p7 (five were run again on 2026-12-31 because the first run read `cpu_shared: yes`), `f9eb3e1` against `e8149f9`, `gpu_shared: no` and `cpu_shared: no` in all 16; code: `src/engine/verify_pass.rs`, `src/engine/round.rs`, `src/engine/block_drafter.rs` |
| One launch, a full state written per token | slower than log and fold at every width: 3.38 against 1.63 ms a pass at M = 5 over 36 layers, and 4.01 for five launches. Screened on spark-1 with other models loaded, so for the choice only | measured: probes:SHA-1432-verify-width/README.md, `gdn/` |

The overflow cases are unreachable in real decode, where q and k are SiLU outputs and `A_log` is a learned decay of a
few units; the hardening exists so that the kernel and its f64 verifier cannot agree on a wrong answer, and it cost no
measurable time (archive proposal `2026-11-29-harden-gdn-recurrence`). Keep the same rule for any rewrite: rare-case
handling goes off the hot loop.

## What MTP needs (SHA-775)

A verify step runs M = k + 1 token rows (M = 5 for MTP k = 4, or M = 2 to 8 for `--mtp` / `--drafter`) through every GDN layer, and when drafts are rejected the state must
resume from the last accepted row. **Decided in SHA-1432: log and fold.** `gdn_recurrence_m<M>` first applies the accepted
tokens of the previous pass from a log, stores that state, then runs its M tokens and logs them, so a pass reads and writes the state
once. The log is 49,344 B a token and layer (each value head keeps its own copy of k, so one buffer can be updated in place), and
`gdn_state_fold` applies it when no pass follows. The decision bar below was 0.5 ms a pass; the one launch saves about 3.9 ms at M = 5
against five one-token launches (unverified inference: isolated times over 36 layers). Both `generate --mtp` (SHA-1493, PR #250) and `generate --drafter` (SHA-884 PR #258, including `--drafts auto` over 2, 4, 6 or 7 drafts in SHA-1545 PR #265) run it via `bind_verify_with` ("What SHA-1493 built" below; code: `src/engine/verify_pass.rs`, `src/engine/round.rs`, `src/engine/block_drafter.rs`). The two designs as they were compared:

- **Snapshot slots.** Write the state after each row into its own slot and resume from the accepted slot. This is
  what vLLM does (one state per draft position, `num_spec + 1` slots, per the 2026-11-18 study cited below) and what
  the cuDNN `frost_fe` verify kernel does (published, below). sparkforge's two state pointers already allow it.
  Arithmetic (unverified): one snapshot is 3.15 MB per layer, 113 MB (108 MiB) per row over 36 layers. Five slots
  hold 566 MB (540 MiB) per request, and writing the four extra snapshots moves 453 MB per verify step, 1.7 ms at
  262.6 GB/s. SHA-775 gives the same 0.45 GB. Unlike a single-step write, 113 MB per row cannot stay in L2, so the
  inference that these writes reach DRAM is reasonable but unverified.
- **Log and fold.** Read the state once per window, step through the rows in registers, and log each row's decay
  (48 floats), key (16 × 128) and delta (48 × 128) per layer, about 33 KB per row per layer in FP32 (arithmetic,
  unverified). After acceptance, fold only the accepted rows into the state, either in a separate pass or deferred
  into the next step's state load. TensorFold does this for its Qwen 3.5 path (published, below). The state is then
  read and written about once per verify step, as in a single-token step.
- **Either design must also restore the conv history.** The causal conv1d in `gemv_gdn_in_proj`'s epilogue keeps its
  own state: the last three inputs of each of 10,240 channels in BF16, 61,440 B per layer, shifted from `conv_in` to
  `conv_out` each step (code: `conv_state_bytes`; `GDN_CONV_PRE` and `GDN_CONV_STORE` in `src/codegen.rs`). After a
  partial rejection that history must stand where it stood after the last accepted row, not after row M. With snapshot
  slots, write a conv history beside each state snapshot: 61,440 B per layer per row, 2.2 MB per row over 36 layers
  (arithmetic, unverified). With log and fold, rebuild it from the pre-step history followed by the accepted rows'
  conv inputs, keeping the last three; the verify step computes those inputs anyway. Keep them (10,240 × 2 B = 20 KB
  per row per layer) until acceptance is known, beside the pre-step history in its own slot (the separate `conv_in` /
  `conv_out` pointers allow it). Restoring only the recurrent matrix would feed rejected tokens into the next step's
  convolution. Check for either design: after a partial rejection, the next step's output, state and conv history must
  match ordinary decode of the accepted prefix.

Our 2026-11-18 study of TensorFold (consumer-gpu-kernel-guide `guides/tensorfold-vs-vllm/report.html`) estimated log
and fold at about 1–4% of decode at 1–8 streams and about 160 MiB less state per request, for the models that study
covered, not Flash Next. Those figures are arithmetic, not measured, and the study found vLLM had a log-and-fold path
only for Kimi-K3, gated to SM10x. Decision experiment for SHA-775: prototype a 5-row window kernel in
sparkforge-probes (state read once, rows looped as in TensorFold's `flashnext_gdn_chain`, final state plus a log
written) and time it against five single-step launches that each write a snapshot, in `verify --bench` and then in
the graph. Choose snapshots if the difference is under 0.5 ms per verify step; the slot design is simpler and already
supported.

**What SHA-775 built and measured (2026-12-29).** Snapshot slots (design D3 of `add-mtp-speculative-decoding`):
`gdn_recurrence` row i reads slot i and writes slot i + 1, the M = 1 kernel per row; `gemv_gdn_in_proj_m5` writes conv
block i per row; after acceptance `state_select` copies slot j + 1, conv block j and the PLE history block j into slot
0 (code). The log-and-fold prototype was not built. The round trace, with PDL overlap removed, gives (measured shares,
probes:SHA-775-mtp/round-shares.txt from runs/2026-12-28-SHA-775-round-nsys, sparkforge `410a89b`; `cpu_shared: yes`
from nsys itself, so for planning):

| term | per round | share of a 73.3 ms round |
|---|---|---|
| `gdn_recurrence`, 180 launches (36 layers × 5 rows) | 4.20 ms, 23.3 µs a launch | 5.7% |
| all per-row verify kernels (recurrence, QSA attention and indexer per row, PLE per row) | 5.96 ms | 8.1% |
| `state_select`, 2 launches | 1.02 ms | 1.4% |

SHA-1432 has since built the width recurrence with a log (above), and SHA-1493 replaced the slots measured here with it. By SHA-775's own rules neither
change was due: the per-row kernels are under D2's 15%, and the copy is under D3's 2%, so indirection is
not needed. The copy's time matches the arithmetic above (about 1.0 ms at 226.1 GB/s): in isolation `state_select`
copies 115.6 MB in 1,066.2 µs, 217 GB/s counting read and write, and `ple_history_save` takes 2.1 µs (measured:
probes:runs/2026-12-29-SHA-775-mtp-kernels-bench-3 (sparkforge `7851da7`, spark-5, CUDA 13.0.88, `gpu_shared: no`, `cpu_shared: no`, 0 failing rows)).

**What SHA-1493 built and measured (2026-12-30, PR #250).** One `gdn_recurrence_m<M>` per GDN layer in the verify pass (36 launches per pass instead of 180 at k = 4), over one state and one log, shared by both `generate --mtp` and `generate --drafter` (code: `src/engine/verify_pass.rs`, `src/engine/round.rs`, `src/engine/block_drafter.rs`). With `--drafter --drafts auto` (SHA-1545, PR #265), the captured graphs for 2, 4, 6 and 7 drafts (M = 3, 5, 7 and 8) share the same state, one log sized for the widest pass, and one `gdn_accepted` count, so rounds can switch draft counts without folding on the host. Four points matter to whoever changes it:

- **The number of rows to fold stays on the GPU.** The kernel reads its `accepted` count through a pointer, and the round is one captured
  graph, so the pointer is fixed. `state_select` copies the right count over a live one from a small table of constants, with the same
  indexed copy that moves the conv and PLE histories, and copies no GDN state. No kernel source changed.
- **The count is not the round's accept index j.** j = 0 means that one row was kept, and a round after a prefill must fold none. The live count
  is therefore its own buffer, 0 at the start and j + 1 after a round.
- **The state in memory is behind between passes.** It lacks the last pass's kept rows until the next pass folds them. Anything else that reads
  the state must run `gdn_state_fold` first (`bind_state_fold`).
- **What the checks see.** With the count left at 0, one short, or one layer's log bound to another, the first pass's logits are still right, so a
  test that stops there passes. The state after select and fold, the plain steps and a second pass each fail (measured:
  probes:SHA-1493-mtp-recurrence-once/logs/tiny-breaks.log, tiny random checkpoint). On Flash Next's weights all of them equal plain decode bit for bit at every accept count (measured:
  probes:runs/2026-12-30-SHA-1493-real-checks, and with the tensor-core QSA attention merged, probes:runs/2026-12-31-SHA-1493-real-checks-merged).

Two round traces a side on one prompt, 64 greedy steps, `f9eb3e1` against `e8149f9`, mean exclusive ms a round (measured shares, planning only:
probes:SHA-1493-mtp-recurrence-once/results/round-table-2026-12-30.md from runs/2026-12-30-SHA-1493-round-before-1, -before-2, -after-1 and -after-2; one trace a side reads `cpu_shared: yes`):

| term | before | after |
|---|---|---|
| recurrence | 3.76 (180 launches) | 1.87 (36 launches of `gdn_recurrence_m5`) |
| `state_select`, 2 launches | 0.99 | 0.05 |
| `gemv_gdn_out_proj_m5`, unchanged code, runs right after the recurrence | 2.69 | 2.41 |
| every other kernel together | 52.15 | 52.10 |
| whole round | 59.59 | 56.42 |

The 3.17 ms agree with the 3.14 ms of the timed runs. Of them 1.89 come from the recurrence and 0.95 from the copy. Alone, `gdn_recurrence_m5` takes 47.0 µs, against 31.5 for each one-token launch, and
`state_select` 16.4 µs for 2.4 MB (measured: probes:runs/2026-12-30-SHA-1493-kernels-bench-2, sparkforge `e8149f9`, `gpu_shared: no`, `cpu_shared: no`, 0 failing rows).

## Prefill: one layer over a 16,384-token chunk

**Wired into `generate` via `engine::chunk::ChunkRunner` (SHA-1361, PR #215; full-prompt checkpoint checks closed in SHA-1599, PR #264).** By default `generate` runs Flash Next prompts in chunks of up to 16,384 tokens, launching `gdn_prefill_mx8` across all 36 GDN layers (code: `src/engine/chunk.rs`). In a node-level trace of a 16K prose prompt at `f0842da` (before SHA-1457 folded the quantizers), all 36 GDN layers with their `in_proj` and `out_proj` GEMMs took 529 ms, 18% of the 2,909 ms chunk (measured shares, planning only: `docs/performance.md` §1, probes:runs/2026-12-28-SHA-1361-ckpt-16k-prose-nsys; `cpu_shared: yes`, so shares only).

**`gdn_prefill` takes 3.49 to 3.58 ms a layer at 16,384 tokens, so 36 layers take 126 to 129 ms: 80 to 82% of the speed that the DRAM peak
allows** (measured: three runs of `6c99537` with different seeds, probes:runs/2026-12-28-SHA-778-gdn-prefill-reviewed-r1 to `-r3`; `verify --bench`, cold L2, `gpu_shared: no`; the
36-layer figure is one layer's time times 36, not a trace of a prefill). vLLM's GDN core takes 308 ms for the 36 layers on GB10
(measured: lab:REPORT.md §13.8); whether that row covers the same steps was not checked.

**MXFP8 output (`gdn_prefill_mx8`, SHA-1457, PR #254).** A prompt chunk runs `gdn_prefill_mx8`, which folds MXFP8 activation quantization directly into `gdn_prefill` and writes the quantized rows and block scales that `gemm_gdn_out_proj` reads (code: `GDN_PREFILL_STORE_MX8` in `src/codegen.rs`, `src/engine/chunk.rs`). At 16,384 tokens it takes 3,492 µs against 3,480 + 1,295 µs for `gdn_prefill` plus `quant_mx8_rows`, saving ~46 ms over 36 layers with 128 registers and 1 block per SM (measured: medians of 3 alternating pairs, `gpu_shared: no` and `cpu_shared: no` in all 6 runs, probes:runs/2026-12-31-SHA-1457-r1-* to `-r3-*`, probes:SHA-1457-quantizer-folds/README.md). Every output byte matches running the host MXFP8 quantizer on `gdn_prefill`'s BF16 output, and the recurrent and conv states match after every chunk part (code: `src/verify/gdn_prefill.rs`). See [prefill-gemm.md](prefill-gemm.md), "sparkforge MXFP8".

**Floor.** With BF16 output, a layer reads 540 MB of input rows, writes 201 MB of output, and moves its 3.15 MB state once each way: 748 MB, 2.85 ms at
262.6 GB/s (unverified arithmetic). With MXFP8 output (`gdn_prefill_mx8`), the output shrinks from 201 MB to 104 MB (`16,384 × 6,144 × 33/32 B`), giving 650 MB and a 2.48 ms floor at 262.6 GB/s (unverified arithmetic).

**How it works** (code: `GDN_PREFILL`, `GDN_PREFILL_BODY` in `src/codegen.rs`). The input is the raw output of `gemm_gdn_in_proj`. One CTA per value head walks
the chunk 16 tokens at a time and keeps the state in registers. Eight warps prepare a block (convolution, SiLU, norms, gates,
and two small triangular matrices); eight warps apply it to the state with three TF32 tensor-core products. This is the
token-by-token rule solved for 16 tokens at once, so only rounding differs. Matrix operands are the raw BF16 keys and queries,
which TF32 holds exactly; their norms are applied later in FP32. Rounding normalized keys and queries instead gave a worst
error 30 times larger (measured on the CPU: probes:SHA-778-gdn-prefill/accuracy_split_tail.out).

| design | 16,384 tokens, one layer | How known |
|---|---:|---|
| First prototype: 8 state warps, 1 warp that solves, inputs loaded into registers | 8.39 ms | measured: `gdn_prefill.out` |
| 4 warps preparing one block ahead, key rows spread over shared-memory banks | 6.33 ms | measured: `gdn_prefill-v2.out` |
| `cp.async` ring two blocks ahead | 4.06–4.13 ms | measured: `gdn_prefill-v3.out` |
| The ring moved onto a 128-byte boundary | 3.35–3.45 ms | measured: `align.out` |
| 4 preparation warps in place of 8 | 3.60 ms | measured: `gdn_prefill-v5.out` |
| TMA box copies in place of `cp.async` | 3.36–3.45 ms, no gain | measured: `align.out` |
| Overflow checks computed for every token | 3.59–3.63 ms, against 3.37–3.45 for checks that only detect and 3.36–3.41 with no checks at all, in the same three rounds | measured: `verify/guards.out` |
| Overflow checks that only detect, exact work in the rare case; `.aligned` barriers | 3.36–3.43 ms | measured: probes:runs/2026-12-28-SHA-778-gdn-prefill-merged-r1 to `-r3` |
| **Shipped (BF16): the same with plain barriers** | 3.49–3.58 ms; interleaved with the `.aligned` ones, 3.47 against 3.44 ms (medians of 6) | measured: runs above; `verify/barriers.out` |
| **Shipped for chunks (`gdn_prefill_mx8`, SHA-1457, PR #254): MXFP8 output folded in** | 3,492 µs (vs 3,480 + 1,295 µs for BF16 + `quant_mx8_rows`; ~46 ms saved over 36 layers) | measured: medians of 3 alternating pairs, probes:runs/2026-12-31-SHA-1457-r1-* to `-r3-*` (`gpu_shared: no`, `cpu_shared: no`) |

Files are in probes:SHA-778-gdn-prefill/.

- **What limits it.** Persistent loops reach 234–240 GB/s here ([../gb10.md](../gb10.md)), which would be 3.1–3.2 ms. With the input in L2 the
  prototype still took about 3.2 ms, so the state warps' own work would have to shrink as well (measured:
  probes:SHA-778-gdn-prefill/ncu).
- **Why plain barriers.** `.aligned`, which `__syncthreads()` also is, is defined only when every thread of the block runs the
  same barrier instruction (published: PTX ISA, `barrier.cta`, read 2026-12-28). Here the state warps and the preparation warps
  run different loops. The `.aligned` form passed every check, but its behaviour is undefined. The plain form
  compiles to 6,360 instructions against 5,272 (measured: `verify/sass.sh`). Most of its cost is at barrier 0, which both groups share.
- **How close it is to f64.** Worst output error 1.12e-2 of the head's largest output at that token (limit 1.56e-2); root mean
  square 2.0e-3 for the output and 2.9e-4 for the state (limits 2.2e-3 and 4.5e-4). An error near 1.1e-2 is one BF16 output landing on the neighbouring value, so the largest error cannot tell a
  TF32 operand from a BF16 one; the root mean square can, and `verify` checks both. `verify` fails on each of 44 deliberately broken versions, on two seeds (measured:
  probes:SHA-778-gdn-prefill/verify/mutations.out).
- **Limits (SHA-1408 open; real-prompt check passed in SHA-1361 / SHA-1599).** Three crafted inputs that `gdn_recurrence` handles are outside the block form: a state so large that its product
  with a block's keys passes FP32 (about 2^120 over the largest scaled key or query); updates, not decays, that shrink a
  head's state more than 32 times within one block; and a query so nearly orthogonal to a head's state that every output cancels
  to less than about 2^-11 of its terms, where rounding the state to TF32 costs as much as the output (unverified arithmetic from codex-review). On the real Flash Next checkpoint, the SHA-1361 / SHA-1599 comparisons passed without hitting any of these extremes: across all 36 GDN layers on the same rows, chunk outputs stayed within 0.001–0.013 of RMS from FP8-rounded decode (0.004–0.008 over a full 16,384-token chunk, 2.9–5.5× closer than unrounded decode) and `gdn_state` within 0.0005 of RMS; whole prompts of 1, 16,384 and 16,385 tokens passed `the_checkpoint_s_prompts_match_token_by_token_references` (measured functional checks, not timings: probes:SHA-1361-flash-next-prefill/checkpoint/layers-full.log, `layers-main.log`, `prompts-full.log`; `docs/kernels.md` Part 3). Hardening the block form for those three crafted extremes remains open in SHA-1408.

## Published, not yet tried on GB10

Looked up 2026-12-02 and 2026-12-10 (FlashInfer v0.7.7, SHA-1194); each entry's numbers were read from the source
that day. Numbers are the authors'. Only one entry besides the lab's vLLM study (last row), a third-party Triton
patch, reports a GB10 measurement, on a much smaller model.

| technique | source, license, date | reported result | what it would test here |
|---|---|---|---|
| One fused CuTe DSL launch per GDN decode step (BA projection, conv and SiLU, q/k scales, delta rule, gated norm, FP8 output, conv shift) and a fused MTP verify step that writes each token's state to its own slot, resuming from slot `accepted − 1` | NVIDIA cuDNN docs, `cudnn.linear_attention.frost` / FlashInfer `frost_fe` backend (experimental), needs FlashInfer main after PR #8131 (2026-10-31) | GB200, batch 1: decode 8.58 → 4.90 µs, verify T = 6 15.01 → 12.77 µs against FlashInfer's `frost`. Validated on cc 10.0 and 12.0 (RTX 5090); cc 12.1 is admitted on the same budget-derived picks without a run of its own (per the docs) | The slot design SHA-775 first used at verify width (SHA-1432 / SHA-1493 later replaced it with log and fold). Our decode kernel is already one launch after the projection |
| CuTe DSL gated delta rule decode for T = 1 to 4, state in BF16, K-last layout `[B, HV, V, K]` | FlashInfer PR #2498 (`gdn_decode_bf16_state.py`), Apache-2.0, merged 2026-02-17 | The PR's author reports 3.62 µs at batch 1, T = 1, on B200 | BF16 state would halve the 226.5 MB per step, but Flash Next's config keeps the state in FP32 (`mamba_ssm_dtype float32`, SHA-770); a BF16 state is an accuracy change, not a kernel change |
| Triton packed GDN decode with one CTA per head looping over 32-wide V tiles (4 warps), instead of four CTAs per head | baladhurgesh97/triton-gdn-decode on Hugging Face, Apache-2.0, undated | On GB10 by its author: vLLM 0.27.1, Qwen3.5-0.8B-NVFP4, 205.45 → 219.90 tok/s decode (+7.0%) | Confirms one CTA per head on GB10 for a small model; sparkforge already does this with 16 warps per head |
| One value head per 1,024-thread block; the conv is fused into the recurrence kernel rather than the projection; a launch loops over all rows of a window with the state held in registers and writes the state once at the end | TensorFold `202e7e26a` (github.com/ashhart/TensorFold, Apache-2.0), `zig/kernels/cuda/flashnext_gdn.cu` (`flashnext_gdn_chain`), commit `aefcdbb60`, 2026-10-15 | No timing in the commit messages | The multi-row verify recurrence: one state read and write per window instead of per row (shipped as `gdn_recurrence_m<M>` in SHA-1432 / SHA-1493). It uses twice our threads (1,024 × 16 floats against our 512 × 8 `float4`), not more bytes in flight: both hold one head's 64 KB state per CTA |
| Log and fold: a verify window logs each row's decay, write and key per layer; `keep` replays only the accepted path onto the state. A later change defers the fold into the next step's state load, writing back at a one-row window or after 24 pending rows | TensorFold `202e7e26a`, `qwen35_keep.cu`; commits `9b8d4aff6` (2026-10-16) and `58c5085fc` (2026-11-02, adapted from Layr-Labs/cudafast-qwen38-27b-tf-engine `d7c540f`) | Snapshotting every row's state took 1.3 GB and capped their 27B model at 8 verify rows; with the log, any window width fits. No time reported | The log-and-fold design sparkforge adopted in SHA-1432 / SHA-1493. Their code path is Qwen 3.5, not Flash Next |
| ReplaySSM: cache each step's inputs (for GDN, the correction term rather than v) in a ring buffer next to a checkpoint state; speculative commit is a pointer move; flush folds committed records into the checkpoint | arXiv 2610.13778 (Liou, Nover, Naik, Skliar, Shovkun, Shahaf, Dao), 2026-10-09; code github.com/Johnny-Liou/ReplaySSM (license not stated) | Large-batch serving: 1.20–1.47× over tuned vLLM for standard decoding and about 1.8× over vLLM's speculative path (paper's figures) | The same idea as log and fold, measured at large batch; at batch 1 on GB10 its value is the state bytes, not concurrency |
| SpecLA: store compact factors during verification and recover the accepted state from them | arXiv 2607.16673, 2026-07-18 | H100: up to 1.70× end to end over autoregressive decoding | Another factor-buffer variant; sparkforge's log format is now shipped in SHA-1432 / SHA-1493 |
| Multi-token verify (MTP) for the batch-invariant KDA recurrence: one slot per request, a span-form step over all `1 + S` rows in one launch, and a settle kernel that records what the span overwrites and rolls the slot back to the kept position, so settling with `a` rows kept leaves the slot bit for bit in the state `a` single decode steps leave; two launches, no host read, CUDA-graph capturable. Same release train: cake_gdp state pools with write slots and BF16/FP16 state with stochastic rounding | FlashInfer PR #9782, Apache-2.0, merged 2026-12-03; cake_gdp PRs #9917 and #9991 (merged 2026-11-24) and follow-ups in v0.7.7 | SM100/SM103/SM107 parts only (B200, GB200, B300, GB300, Vera Rubin); the Cake prefill is SM90/SM100a/SM103a — cc 12.1 is in no gate list. Setup: one layer, 16 heads (GLM-5.3-Flash at TP 4), 6 tokens per request, 3.6–5 rows kept on average; CUPTI kernel time of one round, cold L2 | Not portable — the gate lists exclude cc 12.1. A published point in the MTP verify design space: per-token slots versus one slot per request plus settle. SHA-1432 / SHA-1493 adopted the bit-for-bit settle property with log and fold |
| Cake's generated KDA decode kernels: 23 modules across window lengths T = 1 to 6, most lengths built with 1, 2, 4 and 8 splits. At T = 1, 5 and 6 a rule picks the split from (value heads × batch) against the SM count. T = 5 and 6 use a different formulation (`coefficient-Gram`) from T = 1 to 4 | FlashInfer [PR #4279](https://github.com/flashinfer-ai/flashinfer/pull/4279), Apache-2.0, merged 2026-08-03, read 2026-12-24. Method: CAKE, [arXiv 2608.12629](https://arxiv.org/abs/2608.12629), 2026-08-12 | B200, batch 8 to 128, cold L2, geomean over FlashInfer main: 1.09× at T = 1, 1.07× at T = 2, 1.19× at T = 5, 1.24× at T = 6. No batch-1 number | Not portable: gated to cc 10.0, with BF16 state where Flash Next keeps FP32. Two untried ideas if `gdn_recurrence_m<M>` ever needs more speed at M = 5..8: choose the split for 48 SMs per M instead of keeping M = 1's, and compare the T = 5 formulation with the current row loop |
| Cake's generated KDA prefill: one CTA per (sequence, head), or two with disjoint 64-row halves of the state; each CTA loads all the state rows it owns before it stores any, so the update is in place | FlashInfer [PR #4262](https://github.com/flashinfer-ai/flashinfer/pull/4262), Apache-2.0, merged 2026-08-03, read 2026-12-24 | B200, 8,192 tokens in 1 to 8 sequences, 64 and 96 heads: geomean 2.05× over MoonshotAI's FlashKDA (`_fwd_raw`), the PR's baseline | GDN prefill (SHA-778): the one-CTA-per-head layout is what our decode kernel uses. The PR's kernel keeps BF16 state; Flash Next's is FP32. Gated to cc 10.0; re-derive for 48 SMs. `gdn_prefill` was built from the block algebra, not from this kernel |
| Block-parallel GDN verify that stores no state per token, and one commit launch that rebuilds every GDN layer's accepted state | [HybridSpec, arXiv 2611.04055](https://arxiv.org/abs/2611.04055) (Wang, Zhang, Liu, Li), 2026-11-02, CC BY 4.0, read 2026-12-27 (abstract only); no code link | GPU not stated in the abstract: GDN kernels 1.54–4.04× over the default kernels at lengths 4–16, accepted-state rebuild included; 1.75–1.88× over autoregressive decoding at one request, greedy | The log-and-fold design at verify width, done in one commit launch for all 36 layers rather than one per layer (sparkforge defers the fold into the next pass's `gdn_recurrence_m<M>`, so steady-state rounds need no separate commit launch) |
| GDN identity fast path in vLLM prefill: skip the gather and scatter around the conv and recurrence when a batch has no MTP verification rows | lab:REPORT.md §13.6 (gb10-kernel-lab, live vLLM on GB10) | measured on GB10: prefill 5.95–5.97 → 5.71–5.73 s (−4.0%); a later cleanup also dropped a zero fill (§13.7) | A prefill lesson: a verify-shaped code path should cost nothing when no verify rows are present. Already satisfied in sparkforge, where prompt chunks run `gdn_prefill_mx8` separately from `gdn_recurrence_m<M>` (code: `src/engine/chunk.rs`, `src/engine/verify_pass.rs`) |

## Open questions

- **Snapshots or log and fold for MTP?** **Closed (SHA-1432, SHA-1493 PR #250):** log and fold. In a chained pass of 48 layers it saves 2.87 ms at
  M = 5 against five one-token launches, before the state copy that it also removes (measured:
  probes:SHA-1432-verify-width/results/spark-5-2026-12-29/steps/chain-m5.txt). SHA-775's engine ran snapshots, whose rows took 5.7% of a round
  ("What MTP needs" above). Inside a real round the change saves 3.1 ms at M = 5 and shrinks the arena from 0.71 to 0.20 GiB (SHA-1493, measured, "Tried" above); both `generate --mtp` and `generate --drafter` (including `--drafts auto`) run it (code: `src/engine/verify_pass.rs`, `src/engine/block_drafter.rs`).
- **How does a captured graph resume from the accepted slot? (SHA-775, 2026-12-27.)** **Closed (SHA-775, SHA-1493 PR #250).** The decode graph binds each GDN
  layer's `state_in` and `state_out` to the same `gdn_state` buffer, and `conv_in` and `conv_out` to the same
  `gdn_conv` buffer, so the step updates in place (code: `src/engine/binding.rs`), and a replay always uses the pointers
  it was captured with (code: `src/engine/graph.rs`). A verify step that chains slots (row m reads slot m and writes
  slot m + 1, using the M = 1 kernel per row) leaves the accepted state in slot j, which the next replay cannot pick by
  itself. Three ways were considered:
  - **copy** slot j and conv block j − 1 back to slot 0 after acceptance: 113 MB of state read and written, about 1.0 ms
    per round at `cudaMemcpy`'s measured 226.1 GB/s counting both directions ([../gb10.md](../gb10.md)), plus 2.2 MB of
    conv history (unverified arithmetic);
  - **indirection**: the GDN kernels of the next round read their input slot through a device-side index the accept
    kernel writes. No copy, but the M = 1 kernels' arguments change, and `verify`'s M = 1 checks must cover the indexed
    form;
  - **one graph per outcome** (k + 1 graphs, or CUDA conditional nodes) chosen after acceptance: no copy and no kernel
    change, k + 1 times the capture and graph memory.

  Decision experiment: build the copy first (simplest), time it in the round's node trace, and switch to indirection
  only if the copy is more than about 2% of the round. **Answered (SHA-775, 2026-12-29): the copy, `state_select`,
  takes 1.02 ms, 1.4% of a 73.3 ms round (measured share, "What MTP needs" above), so the copy stays.** Since SHA-1493 (PR #250) no GDN state is
  copied: the state stays in place, and `state_select` (16.4 µs, 2.4 MB) moves only the conv and PLE histories and the `gdn_accepted` count of rows to fold, for both `--mtp` and `--drafter` (including `--drafts auto`, where multiple captured graphs share one state, one log and one count).
- **Hardening `gdn_prefill` / `gdn_prefill_mx8` for its three numeric extremes (SHA-1408)?** **Still open for crafted/adversarial inputs**; real Flash Next prompts up to 16,385 tokens did not hit them (SHA-1361 PR #215/#219/#224, SHA-1599 PR #264: every GDN layer matched FP8-rounded decode within 0.001–0.013 of output RMS and 0.0005 of state RMS, and full prompts passed; measured functional checks: probes:SHA-1361-flash-next-prefill/checkpoint/layers-full.log, `prompts-full.log`). The three extremes outside the block form are listed under "Prefill" → "Limits" above (unverified arithmetic). Decision experiment: if a future model or stress test triggers one, detect it in the block prepare warps and fall back to the scalar token-by-token step for that 16-token block, timing `gdn_prefill_mx8` at 16,384 tokens to confirm no measurable regression on the fast path.
- **What does the recurrence read from DRAM in the graph?** Decision experiment in item 2. If the reads come from DRAM
  and only the writes are absorbed, the graph's 20.8 µs means the kernel's reads already run at about 151 GB/s with
  48 CTAs, and a multi-row verify kernel will pay its state read in full.
- **Does `gemv_gdn_out_proj`'s prefetch cost the recurrence real time?** Decision experiment (SHA-948 comment, test
  1): rerun the PDL A/B with `gemv_gdn_out_proj`'s L2 prefetch removed or given an evict-first hint, and compare the
  GDN window and the 4K step, not the recurrence's own charge.
- **Should `out_proj` fold into the recurrence?** SHA-770 left an optional split-K partial `out_proj` with a
  deterministic last-CTA reduce inside the recurrence: one launch fewer per layer, same bytes. Unverified value: with
  PDL the launch boundary already overlaps. Decision experiment: measure the GDN window with and without it; adopt
  only if the window falls by more than run-to-run variation (about 2%).

## Measuring on GB10

For `gdn_prefill` and `gdn_prefill_mx8`, add `--prefill-tokens 16384`: its rows compare chunks of 1 to 16,384 tokens with f64 and with decode's kernels, check `gdn_prefill_mx8` byte-for-byte against the host quantizer of `gdn_prefill`'s output, and `--bench` times one layer of each (code: `src/verify/gdn_prefill.rs`). For `gdn_recurrence_m<M>` and `gdn_state_fold`, add `--verify-rows 2,3,4,5,6,7,8` or `--mtp 4` (code: `src/verify/gdn_widths.rs`, `src/verify/verify_pass.rs`). The steps below are for decode.

1. `cargo run --release --features cuda -- verify configs/qwen3.8-flash-next-nvfp4.json --bench` on spark-5 times the
   recurrence over 24 rotated states updated in place, runs the 1,000-step drift check, the second-slot check and the
   nine crafted single steps. Keep all of them when changing the kernel.
2. Treat the isolated time as pessimistic and confirm in the graph: `PROFILE=nsys` on a `generate` run, then
   `byte_budget.py` and `window_rank.py` from sparkforge-probes. Rank the GDN window; the recurrence's own GB/s in the
   graph counts L2-absorbed writes and can exceed the DRAM peak. A full-model run stops the spark-5 Flash Next lane
   (`:8112`); ask the user before every stop.
3. Save runs with `tools/save-run.sh <ticket> <label> -- verify <config> --bench` and cite the run directory.
4. For stalls and bytes, Nsight Compute on `verify`'s launch, as root, cold L2 (see
   probes:SHA-916-decode-byte-budget/README.md §2). GB10 has no `dram__` counters: DRAM reads are
   `lts__d_sectors_fill_sysmem` × 32 B.
