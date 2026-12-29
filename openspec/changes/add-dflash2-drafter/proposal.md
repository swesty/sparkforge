# Proposal

## Why

On spark-5, vLLM decodes Flash Next faster with the DFlash2 drafter (`incoai/Qwen3.8-Flash-Next-DFlash2`) than with
the checkpoint's own MTP layer: 60.11 against 51.60 tok/s, averaged over four prompt categories (measured, probes
`SHA-884-dflash2-acceptance`, runs 7 and 1). sparkforge has no DFlash2 drafter. Its MTP round takes about 75 ms, of
which about 20 ms is drafting (75 measured, 20 estimated). DFlash2 drafts a whole block in one pass, estimated at 9.3 ms.

## What Changes

- Read a DFlash2 checkpoint's config and tensors, and refuse one that does not fit the target model.
- Plan and generate the drafter's kernels for blocks of 2 to 8 rows (1 to 7 drafts): the target tap, the context K/V
  projection, the block pass (convolutions, windowed attention, MLP) and the candidate selector.
- Run the drafter through one checked host call each for context and draft, with its own window cache.
- Check every kernel with `verify --drafter`, and the whole drafter against the reference implementation's outputs on
  the real checkpoint. Time the draft pass with `--bench`.

**Expected effect on GB10.** None on `generate` yet. A draft pass takes about 6.3 ms at 5 rows with the target's 4-bit head
(measured on spark-5, against 5.3 ms at the peak read rate). Once wired in, the estimate is about 55 tok/s at 4 drafts over
the same prompts (unverified, probes `category_model.py`), against 31 for plain decode. That is still below vLLM's 60,
because sparkforge's verify pass grows from 45 to 67 ms between 5 and 8 rows; SHA-1432 works on that pass.

## Capabilities

### New Capabilities
- `block-drafter`: what the DFlash2 drafter computes, from target hidden states and one token to a block of drafts.

### Modified Capabilities
- `gpu-verification`: checks and timings of the drafter's kernels, and of the whole drafter against reference outputs.
- `weight-loading`: opening, checking and admitting a drafter checkpoint beside its target, and which head it scores with.
- `kernel-codegen`: the 4-bit draft head's kernels wait for the kernel before them.

## Non-goals

- Wiring the drafter into `generate`. That is a second change under the same ticket, after SHA-775 merges its round,
  verify pass, acceptance and rollback, and after its greedy output is shown to equal plain decode.
- Making the 6-to-8-row verify pass faster. It limits DFlash2 in sparkforge, but it is target-model work.
- Sampled drafts. Drafts stay greedy at every temperature, as in SHA-775; its acceptance rule already allows for that.
- Other DFlash or DFlash2 checkpoints, except where they fit the same config checks. No quantized drafter weights.

## Impact

- New files for the drafter's config, plan, kernels, host calls and checks. Small additions to `src/main.rs` (the
  `--drafter` option), `src/lib.rs` and `src/verify.rs`. No change to the target's plan or kernels.
- No edits to `src/engine/`, where SHA-775 is working.
- About 1.26 GB of drafter weights (key and value projections are held twice, design D3) and 42 MB of window cache in GPU
  memory when the drafter is loaded.
- The attention kernel takes its approach from vLLM's `dflash_attn.cu` (Apache-2.0), with attribution.
