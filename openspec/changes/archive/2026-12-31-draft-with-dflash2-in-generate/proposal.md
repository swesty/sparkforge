# Proposal

## Why

The DFlash2 drafter is built and checked, and a draft pass takes about 6 ms (measured on spark-5, sparkforge-probes
`runs/2026-12-29-SHA-884-pass-pairs-4`), but nothing in the engine calls it. `generate` can draft only with the
checkpoint's MTP layer, at 53.27 tok/s with 3 drafts on the fleet prompts (measured, `docs/performance.md`). vLLM decodes
60.55 tok/s with DFlash2 at 7 drafts and 51.60 with MTP at 4 on the same machine (measured, sparkforge-probes
`SHA-884-dflash2-acceptance`).

## What Changes

- `generate --drafter <dir>` drafts with a DFlash2 checkpoint. `--drafts <k>` (1 to 7) sets the drafts a round verifies,
  and `--drafter-block <rows>` (2 to 8) the rows of the drafter's block, which may be more than k + 1.
- A round is the drafter's block, then the target's existing verify pass, accept step and rollback, then the drafter's
  context for the verified rows. It is one captured graph, as the MTP round is.
- The prompt's last 2,048 positions fill the drafter's cache, from prompt chunks or token by token.
- The drafter's weights, cache and buffers are admitted with the target's, before any copy.
- The report names the drafter and its block.
- Two leftovers of the drafter's earlier changes: the recorded-draft check refuses drafts and hidden states whose
  lengths do not fit each other, and the playbook says that the MTP draft-count runs took the prompt token by token.

## Non-goals

- New drafter or verify kernels. Both exist for every width this change uses.
- Choosing k during a run.
- Verifying several draft sequences at once, or DFlash2 and MTP in one run.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `speculative-decoding`: the drafter option, its round and its context, and the report.
- `weight-loading`: admission of the drafter beside the target.
- `kernel-codegen`: the round's kernels without an MTP layer.
- `gpu-verification`: the check of the round and of its context.

## Impact

- New `src/engine/block_drafter.rs` and `src/verify/block_round.rs`; small changes in `src/engine/{round,verify_pass,memory,graph,chunk,binding}.rs`,
  `src/{plan,codegen,speculation,main}.rs`.
- Device memory with `--drafter` on Flash Next: 1.26 GB of drafter weights, 0.36 GB for the 4-bit head and about 0.2 GB of buffers.
