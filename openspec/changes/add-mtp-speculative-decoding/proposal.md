# Proposal

## Why

Batch-1 decode of Qwen3.8 Flash Next on GB10 is bound by weight bytes. The plain 4K step is 31.47–31.78 ms, about
31.6 tok/s (PR #157). The fleet engine on the same box serves the same checkpoint at 51.60 tok/s with MTP k = 4
(probes `SHA-884-dflash2-acceptance`). sparkforge cannot reach it one token per step. The checkpoint ships one MTP
layer, and the pieces a verify pass needs now exist on main: the M = 2..8 width kernels from SHA-979 and SHA-1322.
What is missing is the runtime that drafts, verifies, accepts and rolls back (SHA-775). Speculation is capstone
target 3, ordered 2026-12-18.

## What Changes

- **MTP drafting.** The checkpoint's MTP layer runs on the device: `pre_fc_norm_embedding` and `fc_embedding` on the
  token's embedding, `pre_fc_norm_hidden` (one norm over all four streams) and `fc_hidden` per stream, then one QSA
  decoder layer with its own KV and indexer cache, 512 W4A16 NVFP4 experts, a BF16 shared expert and router, its two
  HyperConnection mixers, and a final mixer feeding the target `lm_head`. It has no PLE. k = 4 drafts are taken in
  sequence per round, each with the target `lm_head` and an argmax.
- **MTP prefill.** After the prompt is prefilled, the MTP layer runs over every prompt position (token t + 1 paired
  with the target's hidden state at t), so its KV cache covers the prompt before the first round.
- **Verify.** One target pass over M = k + 1 = 5 rows: the last committed token and the four drafts. The GEMVs use the
  merged width kernels. The kernels with no width form (embedding, PLE gather and conv, norms, RoPE and KV append, QSA
  indexer, select and attention, GDN recurrence) run once per row with that row's position, so each row computes what
  M = 1 decode would.
- **Acceptance on the device.**
  - Temperature 0: the longest prefix of drafts equal to the target's argmax, plus the target's token after it.
  - Temperature above 0: standard rejection sampling with greedy (one-hot) drafts, as the fleet engine runs it. Draft
    d at row i is accepted with probability p_i(d); on the first rejection the output is drawn from p_i with d removed;
    if all drafts pass, a bonus token is drawn from the last row. The output distribution equals the target's.
  - The accept kernel advances the committed length, token history, remaining budget and RNG offset, stops at a stop
    token or the budget, and writes a result slot. No host work happens between rounds.
- **Rollback.** The GDN recurrence keeps the state after each verify row in its own slot, and the conv history and the
  PLE conv history keep a block per row. The next round resumes from the accepted row's slot. KV and indexer entries
  past the committed length are invisible to later rows and are rewritten by the next round.
- **PLE rows on the device.** The verify rows' n-gram PLE rows come from a device-side hash of the device token
  history (the same hash as `PleHash`), from the resident PLE table, as the parent design's decision 6 requires.
  In disk mode speculation is refused with a message naming the reason, and decode runs without it.
- **QSA index sharing, on by default.** Drafts 2..k reuse the first draft's indexer selection, as vLLM's
  `index_share_for_mtp_iteration` does. The checkpoint's config does not set the key, and vLLM's config class for this
  model (`Qwen4ExpTextConfig`, `model_type` `qwen4_exp_text`) defaults it to true, so vLLM's MTP drafting shares;
  sparkforge does the same. `--mtp-index-share off` turns it off, as the vLLM speculative-config key of the same name
  does, and its effect on acceptance and draft time is measured.
- **Graph capture.** One captured graph per speculative round (catch-up MTP pass, k − 1 further drafts, verify, accept),
  replayed with no host work between rounds.
- **CLI and reporting.** `generate --mtp <k>` (k = 1..4, 4 the target) turns speculation on. Runs print tok/s,
  rounds, mean accepted length, and acceptance by draft position. Greedy output with `--mtp` matches the output
  without it token for token.

**Expected GB10 effect.** A round is about 4.9 ms per draft (the 12-bit `lm_head` at M = 1 is 3.8–4.2 ms of it,
measured) plus a width-5 verify. The measured isolated sum of the width-5 GEMV classes is 48.76 ms
(probes:`runs/2026-12-27-SHA-1322-widths-auto-merged-retime`) plus about 2.0 ms per row of non-GEMV kernels
(unverified sum of measured rows), about 78 ms a round. At the fleet engine's measured acceptance length of 3.03
tokens per round at k = 4, that is about 39 tok/s, against 31.6 tok/s plain (unverified inference). Reaching the fleet
engine's 51.6 tok/s needs the separately filed byte cuts (a truncated draft head among them). The measurement:
`generate --mtp 4` on the fleet A/B prompts (8 prompts, 384 tokens, temperature 0, thinking off) on spark-5, reporting
tok/s, mean accepted length and per-position acceptance beside the same prompts without `--mtp`, saved with
`tools/save-run.sh`.

## Non-goals

- Batch sizes above 1, tree or multi-branch drafts, and drafters other than the checkpoint's MTP layer (DFlash2 is
  SHA-884).
- Probabilistic drafts (sampling drafts from the MTP distribution and keeping its logits for the ratio test). The fleet
  engine drafts greedily; probabilistic drafts are a later option.
- New width kernels for attention, the indexer, the GDN recurrence, norms or the PLE gather. They run once per row
  here; fused width forms are follow-ups if the per-row cost measures high.
- A truncated or cheaper draft head, and other byte cuts to the draft or verify. They are filed separately.
- Speculation with the PLE table on disk. Decode falls back to plain steps there.
- Top-k, top-p or penalties. Sampling stays temperature-only, as in plain decode.

## Capabilities

### New Capabilities
- `speculative-decoding`: MTP drafting, the verify pass, the acceptance rule at temperature 0 and above, state rollback,
  the captured round, the refusal in disk PLE mode, and the CLI and reported metrics.

### Modified Capabilities
- `kernel-codegen`: new generated kernels for the MTP input fusion, the device-side PLE n-gram hash, the accept kernel
  at temperature 0 and above, and slot-indexed GDN state for the recurrence and conv.
- `gpu-verification`: checks for the MTP layer against the CPU reference, the accept kernel (exact at temperature 0,
  distribution at temperature above 0), the device PLE hash against `PleHash`, slot-indexed GDN kernels against the
  in-place ones, and a verify row against M = 1 decode bit for bit.
- `weight-loading`: the decode load keeps the MTP layer's tensors, as it does today; speculation admits its extra state.

## Impact

- **Code:** `src/engine/program.rs` (MTP and verify stages), `src/engine/binding.rs` (MTP launches, per-row headers,
  slot-indexed state), `src/engine/arena.rs` (state slots, MTP KV, provisional room of k + 1), `src/engine/graph.rs`
  (round capture), `src/engine/ple.rs` (hash parameters to the device), `src/codegen.rs` (new kernels), `src/plan.rs`
  (MTP layer plan, verify widths), `src/main.rs` (`generate --mtp`), `src/verify.rs` (new checks).
- **Memory:** the MTP layer's 1.60 GB of weights are already part of the decode load (code: `load_plan::plan` copies
  every checked tensor); GDN state slots take (k + 2) × 113 MB, 0.68 GB at k = 4, of which 0.57 GB is new; the resident
  PLE table is required. Resident mode fits (measured, task 1.1): 105.40 GB copied with the MTP layer, MemAvailable
  117.7 GiB before and 17.7 GiB after (probes:`runs/2026-12-27-SHA-775-ple-resident-fit`).
- **spark-5:** full-model runs stop the Flash Next lane `vllm_qwen38_next` (:8112); the user is asked before every stop.
- **Specs:** a new `speculative-decoding` spec; deltas to `kernel-codegen`, `gpu-verification` and `weight-loading`.
