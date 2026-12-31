# Proposal

## Why

A speculative round checks its drafts in one 5-row pass of the target model, but the Gated DeltaNet (GDN) recurrence still
runs once per row in that pass, and each run reads and writes the layer's whole 3.15 MB state. SHA-1432 merged a kernel that takes all
rows in one launch (`gdn_recurrence_m<M>`), and `verify` checks it, but `generate --mtp` does not use it yet.

## What Changes

- A verify pass launches `gdn_recurrence_m<M>` once per GDN layer (36 launches a round at K = 4 in place of 180). The launch first
  applies the updates the last round kept, then runs this round's rows and logs their updates.
- Each GDN layer keeps one state and one update log. The K + 1 extra copies of the state go.
- The end-of-round copy (`state_select`) no longer moves GDN states. It copies the conv and PLE histories, as today, and the
  number of rows kept, which tells the next round how many logged updates to apply.
- Leaving speculation gets a step that applies the kept rows' updates to the state (`gdn_state_fold`), so plain decode can continue.
  `generate` never does this today; the real-weights check does.
- The real-weights check compares the states and histories themselves, not only the logits after them, and adds a second pass after
  each accepted count, because one pass never makes the new kernel apply a real log.

No output changes: the same token ids as before and as plain greedy decode.

### Expected effect on GB10

| what | now | after | how known |
|---|---|---|---|
| recurrence, per layer and round (K = 4) | 5 launches of 31.0 us | 1 launch of 46.7 us | measured alone, SHA-1432, spark-5 |
| recurrence, per round | 3.70 ms | about 1.7 ms | now: measured in a round trace (nsys, for planning); after: unverified, 36 x 46.7 us |
| `state_select`, per round | 1.007 ms | a few us | now: same trace; after: unverified, it moves 2.4 MB in place of 115.6 |
| round | | up to about 2.9 ms less | unverified estimate, from SHA-1432's chained pass (2.87 ms) |
| memory at K = 4 | 679 MB of GDN state | 113 MB of state and 14 MB of log | arithmetic |

The round took 68.7 ms in that trace. SHA-1484 has since made drafting cheaper, so this change's own "before" runs give the number to compare
with. It is measured on spark-5 as pairs of `main` against this branch: a round trace a side, and `generate --mtp 4` on the eight fleet prompts, from
runs whose record says `gpu_shared: no` and `cpu_shared: no`.

## Non-goals

- The kernels themselves: `gdn_recurrence_m<M>`, `gdn_state_fold` and `state_select` keep their source.
- A `generate` mode that switches between speculative and plain decode in one run.
- Plain decode, prefill, the conv and PLE histories, and the draft layer, which has no GDN.
- The DFlash2 drafter.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `speculative-decoding`: a round runs each GDN layer's recurrence once; what the state is after a round; what must happen before a plain step.
- `kernel-codegen`: the select kernel hands on the count of kept rows in place of the GDN state.
- `gpu-verification`: the verify pass check compares states and histories, and runs a second pass.
- `weight-loading`: what speculation's extra memory consists of.

## Impact

- Code: `src/engine/verify_pass.rs`, `src/engine/round.rs`, `src/engine/arena.rs`, `src/verify/verify_pass.rs`, the memory line `generate --mtp` prints
  (`src/main.rs`), `tests/verify_program.rs`, `tests/flash_next.rs`.
- Docs: `README.md`, `docs/performance.md`, `docs/kernels.md`, `knowledge/playbooks/gdn-recurrence.md`, the capstone report.
- Measuring needs the spark-5 vLLM lane stopped, with the user's go-ahead.
