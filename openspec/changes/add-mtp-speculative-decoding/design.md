# Design

## Context

See proposal.md for motivation. The state this design starts from, at main `8f9d730`:

- **Plain decode.** `DecodeProgram::build` (`src/engine/program.rs`) lists the stages; `BoundDecode`
  (`src/engine/binding.rs`) binds one M = 1 launch list; `DecodeGraph::capture` (`src/engine/graph.rs`) captures it
  with fixed pointers. Kernels read `Header("position")`, `Header("token")`, `Header("remaining")` and
  `Header("rng_offset")`, and the step ends in `argmax_advance` or the two `sample_temperature_*` kernels (Gumbel-max
  over Philox4x32-10, `src/codegen.rs`). `generate` runs the PLE table on disk: per step the host hashes the history
  (`PleHash`, `src/engine/ple.rs`), gathers the rows and writes `Scratch("ple_rows")` before each replay (code).
- **State updated in place.** `gdn_recurrence` binds `state_in` and `state_out` to the same `Layer(l, "gdn_state")`,
  the GDN conv lives inside `gemv_gdn_in_proj` with `conv_in` = `conv_out`, and `ple_conv_norm_apply` updates
  `Layer(l, "ple_conv")` in place (code). The arena already takes a `state_slots` count (`src/engine/arena.rs`).
- **Width kernels on main.** SHA-979 and SHA-1322 added `_m<M>` variants for M = 2..8 of every decode GEMV class
  (dense BF16 and 12-bit, MXFP8, the HyperConnection mixers, the router and the F9 MoE layer), bitwise equal per row
  to M = 1. `gemv_gdn_in_proj_m<M>` writes the conv state after each token to its own block (archived design D7).
  Kernels with no width form: `embed_gather`, `ple_ngram_gather`, `ple_conv_norm_apply`, `qsa_index_prep`,
  `qsa_index_select`, `qsa_qk_norm_rope_kv_append`, `qsa_sparse_attention`, `gdn_recurrence` (code).
- **The MTP layer** (checkpoint index and `configs/qwen3.8-flash-next-nvfp4.json`; vLLM
  `0.1.dev21553+gab86b7073.d20261004` `models/qwen4_exp/nvidia/mtp.py`; mlx-vlm 0.7.9 `qwen4_exp_mtp.py`):
  `fc_embedding`, `fc_hidden`, `pre_fc_norm_embedding`, `pre_fc_norm_hidden` and the final `hyper_connection_mixer`
  are BF16; the decoder layer has BF16 `q_proj`/`k_proj`/`v_proj`/`o_proj` with norms and an indexer, two
  HyperConnection mixers, a BF16 router and shared expert, and 512 routed experts in `W4A16_NVFP4` (weight-only, which
  `config.rs` reads as `Nvfp4WeightOnly`). No PLE. Its draft feeds the target `lm_head`. The decode load already
  copies and admits these tensors, experts packed, with or without speculation (`load_plan::plan` covers every checked
  tensor; code).
- **What the fleet engine does** (vLLM `config/speculative.py`, `v1/spec_decode/llm_base_proposer.py`, lane command line
  on spark-5): MTP k = 4, `draft_sample_method` "greedy", `rejection_sample_method` "standard". Its first draft pass
  each round runs over all k + 1 verified positions with the target's hidden states. `index_share_for_mtp_iteration`
  comes from the checkpoint's text config object (`config/speculative.py:868`, `getattr(text_config, ..., False)`).
  The served snapshot's `config.json` (6c01ac37, `model_type` `qwen4_exp` / `qwen4_exp_text`) does not set the key,
  so the config class's default applies: `Qwen4ExpTextConfig.__init__` defaults it to `True`
  (`models/qwen4_exp/config.py:77`), and vLLM's MTP drafting shares indices for this checkpoint (code). The
  speculative config's own `index_share_for_mtp_iteration` overrides it either way (`config/speculative.py:1694`).
  The spark-5 lane itself no longer runs MTP: its launcher replaces `{"method":"mtp","num_speculative_tokens":4}`
  with DFlash2 (`incoai/Qwen3.8-Flash-Next-DFlash2`, 7 draft tokens; lane log 2026-12-28), so the lane cannot show
  the sharing path. The baseline this change is compared with (51.60 tok/s; acceptance 0.778 / 0.567 / 0.398 / 0.287)
  was measured on the lane while it still served MTP k = 4: probes `SHA-884-dflash2-acceptance`, run 1
  (`mtp4-live`, 2026-12-18), whose `results/run1/live-spec.txt` records `{"method":"mtp","num_speculative_tokens":4}`,
  over `bench.py`'s eight prompts (two each of code, math, prose and chat; thinking off; temperature 0; `max_tokens`
  384; two repetitions; `results/run1/mtp4-live.json`). sparkforge's runs use the same eight prompt texts and 384
  tokens (probes `SHA-775-mtp/ab-prompts.json`, made by `make-ab-prompts.py` from `bench.py`); the engines differ, so the
  comparison is of the same workload on two engines. The lane
  moved to DFlash2 on 2026-12-19 (run 9), and the MTP container is kept, stopped, as `vllm_qwen38_next-mtp`
  (measured).
- **Parent design** `add-inference-engine`: decision 3 (one graph per speculative step, accept on the device, result
  ring), decision 6 (speculation needs the resident PLE table), decision 8 (committed length, provisional room of
  k + 1, shape-invariant math, token history on the device, state snapshots).

## Goals / Non-Goals

**Goals:**

- A round's output is a function of the committed state alone: greedy output is identical with and without `--mtp`,
  and every verify row is bitwise a plain step.
- No host work inside or between rounds; the host reads results once per batch of rounds.
- Every new kernel is checked by `verify` before it runs in `generate`.
- Measure first where the design rests on an unverified number (memory fit, per-row overhead, copy cost, MTP prefill
  time), and say which result would change the design.

**Non-Goals:**

- Fusing the per-row kernels into width forms. They are follow-ups decided by the per-row measurement (D2).
- Changing the plain decode program or its plan. Without `--mtp`, plan JSON and admitted bytes stay byte-identical.
  The kernel cache key stays identical for every model but Flash Next. Flash Next's plain kernel source changes in three
  places that the MTP layer shares with plain decode: the QSA indexer ring's own slot count, the index RoPE with both
  products' rounding written out, and the HyperConnection up's step inputs as plain pointers. So its cache key changes
  once, deliberately; `tests/verify_rows.rs` records the new key.

## Decisions

### D1. A round: catch-up, drafts, verify, accept

Notation: the target has processed positions below P; the pending token y at P is known but not yet processed.

1. **Catch-up.** The MTP layer runs at width k + 1 over positions B..B + k, where row i takes the embedding of the
   token after B + i and the target's final pre-mixer streams at B + i (both from the previous verify), and writes its
   KV and indexer entries at B + i. Rows past the accepted count j are computed but never read. The row-j output (chosen
   on the device) goes through `lm_head` at M = 1 and an argmax: draft 1.
2. **Drafts 2..k.** The MTP layer at M = 1, each taking the embedding of the previous draft and the MTP's own
   combined streams from the previous MTP row, then `lm_head` and an argmax.
3. **Verify.** The target at width k + 1 over y, d1..dk at positions P..P + k, through `lm_head` at width k + 1.
4. **Accept** (D4), then **select** the state of the accepted row (D3).

After the prompt is prefilled, the prefill writes the last prompt position's streams to row 0 of the catch-up input,
y to the token list, and j = 0, so the first round is the same graph with B = P − 1.

**Why the catch-up pass.** The MTP KV for positions the drafts visited was computed from the MTP's own streams, not
the target's. vLLM rewrites those entries from the target's hidden states, and its measured acceptance (AL 3.035 at
k = 4) is the reference this work is compared against.

**Alternatives considered:**

- mlx-vlm's form: keep the drafts' MTP KV and run the MTP layer only on the remainder and the bonus token. One width
  fewer to build, but the cache holds entries the model was not trained to read, and acceptance would not be
  comparable with the fleet engine's.
- Catch-up as k + 1 M = 1 MTP passes. No new width variants for the MTP layer's linears, but about k + 1 times the
  MTP layer's weight reads; kept as the fallback if a width variant is missing for an MTP linear.

### D2. The verify pass: width GEMVs, per-row kernels for the rest

The verify program is stage-major: each GEMV class runs once at width k + 1 (the merged variants); each kernel with
no width form runs once per row, in row order, reading row i's slice of the width buffers through a `View` and its
position from a per-row header that a small kernel fills with P + i at the start of the pass. Within a QSA layer, all
rows append their K/V and indexer keys before any row attends, and row i attends with its own position, so it sees
exactly positions below P + i + 1 (spec: "Each verify row computes what plain decode would").

**Cost.** The width-5 GEMV classes sum to 48.76 ms (measured, probes:`runs/2026-12-27-SHA-1322-widths-auto-merged-retime`).
The per-row kernels are about 2.0 ms per row: `gdn_recurrence` 31.6 µs × 36, `qsa_sparse_attention` 32.9 µs × 12,
indexer prep and select about 0.2 ms (measured rows; the sum and the untimed norms are unverified). That is about
10 ms of a 78 ms round.

**Decision experiment.** Task 6.4 traces one verify pass and one draft with nsys. If the per-row kernels take more
than 15% of the round, a width form of `gdn_recurrence` (one state read for all rows) is the first follow-up filed.

**Alternatives considered:** width forms of the recurrence and attention now. They change M = 1 math that SHA-979
kept bitwise, and nothing measured yet says they are the largest term.

### D3. Rollback by snapshot slots and a device-side copy

`gdn_recurrence` row i reads slot i and writes slot i + 1 (the M = 1 kernel with separate source and destination, a
form `verify` already checks). `gemv_gdn_in_proj_m<M>` writes conv block i per row. `ple_conv_norm_apply` runs in place
per row, and a copy after each row saves its history to block i. After acceptance, `state_select` reads j from device
memory and copies slot j + 1, conv block j and PLE history block j into slot 0, which the next round reads. KV, raw
ring and compressed-key entries past the committed length need no rollback: they are invisible to later rows and the
next round rewrites them, with rings sized for k + 1 provisional positions (parent decision 8). The indexer's raw-key
ring is indexed by position modulo its slot count, so it holds R + k slots (R in plain decode): with only R, the last
row of a round that keeps no draft lands on the slot of the open group's first committed key, which the group's
compression reads after the rollback (found while building task 4.2). Every kernel that touches the ring indexes it by the
same slot count: decode's indexer, the verify pass's, and QSA prefill's `qsa_prefill_prep` (`RING`, from
`qsa_ring_slots`). Main's prefill, merged into this change after SHA-757, still used R; with widths planned, a prompt
chunk then left the open group's raw keys where decode does not read them, and `verify --mtp 4`'s check of the stage
against decode token by token failed (`runs/2026-12-28-SHA-775-mtp-real-checks`).

**Cost.** 113 MB of GDN state read and written per round, about 1.0 ms at the measured 226.1 GB/s copy rate, plus
about 2.2 MB of conv history (unverified arithmetic, `knowledge/playbooks/gdn-recurrence.md`). Slots: (k + 2) × 113 MB, 0.68 GB at k = 4, of which k + 1 slots (0.57 GB) are new.

**Decision.** Copy first; if task 6.4 shows the select over 2% of the round, switch to indirection (the next round's
row 0 reads its slot through a device-side index).

**Alternatives considered:** indirection now (changes the M = 1 kernels' arguments and their checks); one graph per
outcome or conditional nodes (k + 1 graphs); recomputing from the pre-verify state (stores every row's gates and
projections, and adds a pass).

### D4. Acceptance: greedy drafts, standard rejection sampling

**Temperature 0.** A per-row argmax (the `argmax_advance` reduction without the advance) feeds the accept kernel,
which keeps the longest prefix of drafts equal to their row's argmax, then emits the argmax at the first mismatch or
after the last draft.

**Temperature T > 0.** Drafts stay greedy, as the fleet engine's are. The proposal q is then one-hot, and standard
rejection sampling reduces to: accept draft d at row i with probability p_i(d); on rejection draw from p_i with d
removed. A per-row partial kernel (the `sample_temperature_partials` structure) computes the row's max and log-sum-exp
of z/T, the logit of the row's draft, and two Gumbel-max candidates with the same Philox noise, one over all tokens
and one excluding the draft. The accept kernel turns p_i(d) into an accept test with one more Philox uniform per row,
emits the excluding candidate at the first rejection, or row k's full candidate when every draft passes. Gumbel-max
over z/T with d excluded is an exact draw from p_i with d removed and renormalized, so the output distribution is the
target's.

**A round cut short.** The budget or a stop token can end a round after n of its j + 1 tokens. The last emitted token
is the pending one, so the state kept is verify row n − 1's and the acceptance counters count the n − 1 drafts before
it: j for a whole round, less for a cut one. Both kernels take T no lower than f32's least positive value (any
temperature `generate` accepts), so z/T of a BF16 logit stays finite in f64.

The accept kernel also advances the committed position, writes the emitted tokens into the device token history,
decrements the budget, stops at a stop token, sets the finished flag, advances the RNG offset by a fixed amount per
round, and writes the round's tokens and count to the result ring.

**Alternatives considered:** probabilistic drafts with stored draft logits (k × 248,320 BF16 per round and a full
residual max(0, p − q) pass); higher acceptance at high temperature is possible, but it is not what the fleet engine
measured. Listed as a non-goal.

### D5. PLE rows from a device-side hash and the resident table

`ple_ngram_rows` computes each verify row's table rows from the device token history (the `PleHash` arithmetic:
i64 multiply-xor, EOS stop and padding, `rem_euclid` per head) and copies the row bytes from the resident shards into
`Scratch("ple_rows")` in the layout `ple_ngram_gather` reads today, so the gather is unchanged. `--mtp` selects
resident mode; with the table on disk, speculation is off and `generate` says why (spec).

**Alternatives considered:** a host round trip per round (split the graph after the drafts, gather on the host, run
verify): today's per-step pattern, amortized over AL tokens, but it breaks the one-graph round; kept as the fallback
if resident mode does not fit (task 1.1). Flux's disk-backed split verify (SHA-882 section of the parent design) for
the same reason.

**Result.** Task 1.1 measured that resident mode fits: `load-weights --ple resident` copied 105.40 GB (98.16 GiB, MTP
layer included) and left MemAvailable at 17.7 GiB of 117.7 GiB (probes:`runs/2026-12-27-SHA-775-ple-resident-fit`).
D5 is taken; the host round trip is not built.

### D6. Index sharing follows the checkpoint, and is on when the checkpoint is silent

Whether drafts 2..k share is decided, first match wins, by `--mtp-index-share on|off`, then the checkpoint's
`index_share_for_mtp_iteration`, then on: the value vLLM's `Qwen4ExpTextConfig` gives a config that does not set the
key, so sparkforge drafts the way the model's serving code does (code; see Context). With sharing the round captures
the variant in which the catch-up saves row j's `qsa_index_select` output for the MTP layer and drafts 2..k skip
`qsa_index_prep` and `qsa_index_select`, reading the saved selection plus their own new positions (task 4.3, after
b12x 1.5.0 `qsa_prepare_draft_selection`). vLLM's `compact_topk_indices` maps the anchors the same way.
`--mtp-index-share off` captures the variant in which every draft runs the indexer, and the run reports acceptance and
draft time both ways (task 6.2).

The model spec keeps the checkpoint's value as written (absent, true or false), and `speculation::choose` applies the
default, so a checkpoint that does not set the key plans and writes plan.json exactly as before.

### D7. MTP prefill with the width kernels

After the target prefill, the MTP layer runs over prompt positions 0..P − 2 in groups of 8 with the width-8 variants
and per-row attention, the same program as the catch-up at another width. The routed experts are W4A16 and have no
grouped prefill GEMM (`plan.rs` notes this), and quantizing their activations to reuse the W4A4 prefill GEMM would
change the model's math.

**With prompt chunks (task 5.5).** Since SHA-1361, `generate` ingests a Flash Next prompt in chunks of up to 16,384
tokens and runs decode's final mixer for the last token only, so the target's final streams of the other positions
exist only inside a chunk, which the next chunk overwrites. The chunk runner borrows the decode memory, so the MTP lists
(captured on the decode graph) cannot replay between chunks. After each chunk, `hc_down_pre_m8` (the combine of the
width down, SHA-1336, bitwise the M = 1 kernel's `state_out` per token) therefore writes every row's final streams into
one buffer of P × 20,480 bytes; the chunk stores injections as `[tokens][streams]` and the kernel reads them at stride
YS, so one 2D copy restrides them first, and a chunk of fewer than 8 rows runs decode's final mixer row by row. Once the
prompt is in, the MTP lists run from that buffer as above. `--token-by-token` keeps the per-step MTP prefill. The
chunk's MoE down adds expert outputs with bf16x2 atomics (`Combine::Atomic`), whose order varies, so a chunked prompt
can end in different bits from run to run and greedy output can flip at a near-tie, with or without `--mtp` (measured:
plain prompt 4's first token 36, 760, 36, 760 over four runs, probes `runs/2026-12-29-SHA-775-p4-first-plain-1..4`).
The exact-output checks of tasks 6.1 and 6.2 therefore use `--token-by-token`, which repeats bit for bit.

**Cost.** Unknown; at an unverified ~1.5 ms per group of 8, a 4K prompt adds about 0.8 s to time to first token.
Task 6.3 measures it. If it exceeds 10% of the prompt's prefill time, a W4A16 grouped prefill GEMM is filed.

### D8. One captured graph per (k, index sharing); a result ring read per batch

At load, `generate --mtp k` captures the round graph once. The host replays it in batches of R rounds (R = 8 to
start), then reads the result ring once: R slots of up to k + 1 tokens and a count, plus the finished flag. The accept
kernels do nothing once the flag is set, so rounds after the run finishes emit nothing; the other round kernels still
run, so a stop token early in a batch costs up to R − 1 wasted rounds (a known limit: the batch is sized to the
remaining budget, `min(R, ceil(remaining / (k + 1)))`, so a run that ends on its budget wastes none). The first round starts
from the state the prefill leaves (D1). Timing reports tokens per second over the whole run and the acceptance
counters the accept kernel keeps on the device.

### D9. Planning the MTP layer and its widths

The planner adds the MTP layer's linears as decode ops (BF16 GEMVs for the projections and router, the F9 MoE layer
for its W4A16 experts and BF16 shared expert at M = 1 and at the catch-up width) and passes `verify_rows = [k + 1, 8]`
for the verify and the MTP prefill. Without `--mtp` the options are unchanged, so plain plans stay byte-identical (spec).

The MTP layer's formats differ from the main layers' (config `quantization_config`): its attention projections, router
and shared expert are BF16 (the `ignore` list), where the main QSA layers' projections and shared experts are MXFP8.
The attention projections stack into one BF16 `qsa_in_proj` GEMV, which the fused class already supports; `fc_hidden`
is one matrix applied to each of the four streams, the BF16 GEMV at width 4.

### D10. F9 takes the shared expert's format as a parameter

F9 (`moe_mixed_gate_up`, `moe_mixed_down` and their `_m<M>` forms) fuses NVFP4 routed experts with an MXFP8 shared
expert, the main layers' formats, and `plan_moe_layer` requires MXFP8. The MTP shared expert is BF16. F9's shared CTAs
are a separate `blockIdx` range from the routed ones, so the format touches only their prefetch, row pointers and dot
(`mx8_dot`, `mx8_dot_rows`; code). The shared format becomes a fill of the template: MXFP8 emits today's source byte for
byte; BF16 reads `2·H`-byte rows with no scales through a new warp dot (`bf16_dot`, `bf16_dot_rows`) that returns f64
sums like `mx8_dot`, so the f64 gated combine is unchanged. `MoeLayerPlan` records the shared format; `verify` checks the
BF16 form bitwise per row against M = 1 as it does the MXFP8 one.

**Alternatives considered (user decision, 2026-12-27):** an MTP-only MoE kernel pair (duplicates the routed half); the
composed path with BF16 shared GEMVs at M = 1 only (no widths: the catch-up becomes k + 1 MTP passes and MTP prefill
runs a token at a time). Converting the shared expert to MXFP8 at load would change the model's math and is excluded.

### D11. The MTP mixers' BF16 norms widen to F32 on the device

The MTP mixers' `hc_norm` weights are BF16 in the checkpoint, F32 in the main model, and the mixer kernels read F32
(`src/hc.rs`). With `--mtp`, a one-time device copy at load widens the three norms (3 × 10,240 values, exact) into the
arena; the plain load is unchanged.

## Risks / Trade-offs

- [The resident PLE table plus the MTP layer might not fit beside the arena] → resolved by task 1.1 (measured): 105.40 GB
  resident with the MTP layer, 17.7 GiB of MemAvailable left. What remains for admission to check at load: 0.57 GB of
  new GDN slots, the MTP KV and indexer caches, k + 1 provisional positions, the decode arena and the 4 GiB
  `HEADROOM_BYTES`; it refuses before any copy when they do not fit.
- [The round model predicts about 39 tok/s at k = 4, short of the fleet engine's 51.6] → the done-when is the
  measurement, not a number; the node trace (task 6.4) names the largest terms for the follow-ups (draft head,
  per-row kernels).
- [The MTP layer's numerics differ from vLLM's (BF16 accumulation order, W4A16 dequant)] → `verify` checks it against
  the CPU reference built from the model's reference implementation, and acceptance is compared with vLLM's 0.778 /
  0.567 / 0.398 / 0.287 per position.
- [A chi-squared test can fail by chance] → fixed offsets and the 0.001 level make the check deterministic for a given
  build.
- [k + 2 GDN slots and k + 1 provisional positions cost memory: about 0.68 GB of state at k = 4] → admitted up front;
  refused before any copy when it does not fit.

## Migration Plan

Speculation is behind `--mtp`. Plain decode's plans and admission do not change, so rollback is not passing the flag.
Flash Next's kernel cache key changes once (Non-Goals), so the first plain run after the merge compiles its kernels
again; other models keep their cached kernels. Specs merge with `openspec archive add-mtp-speculative-decoding` after the PR.

## Open Questions

- The batch size R of rounds per host read (D8): 8 to start, tuned from the trace without changing the design.
- What index sharing costs in acceptance and saves in draft time on GB10: task 6.2 measures both ways. The default
  stays on, as the model is served, unless that result gives the user a reason to change it.
