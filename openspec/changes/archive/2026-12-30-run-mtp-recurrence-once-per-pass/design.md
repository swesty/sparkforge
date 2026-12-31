# Design

## Context

See proposal.md for the motivation. In a round today, GDN verify row i reads state slot i and writes slot i + 1, and `state_select`
copies slot j + 1 back to slot 0 for the j drafts kept (design D3 of the archived change `add-mtp-speculative-decoding`). `gdn_recurrence_m<M>`
(design D4 of `speed-up-wide-verify-kernels`) keeps one state and a log of per-token updates. It reads how many logged updates to apply from device memory.

A prototype of the engine change exists from SHA-1432 (sparkforge-probes `SHA-1432-verify-width/engine-one-launch-recurrence.patch`). It still applies
to `main` `4708c27` except in one test file.

Who touches the GDN state on `main` (read from the code): prefill and the plain step write it before the first round; the verify pass and `state_select`
use it in rounds; `generate --mtp` never runs a plain step after a round; the real-weights verify pass check does.

## Goals / Non-Goals

**Goals:** one recurrence launch per GDN layer in a round, no host work added, and the same bits everywhere.

**Non-Goals:** keeping the slot design as an option. Two rollback paths would each need checking, and the slot path has no advantage left.

## Decisions

### D1. The select kernel writes the count, from a small table

The accept kernel writes j, the drafts kept. The recurrence needs j + 1, the rows kept, and needs 0 in the first round after a prefill, where j is also 0.
So the count is its own value. A buffer holds the live count (0 at the start), then the constants 1 to 8, 16 bytes each, and the first `state_select` copy moves
constant j + 1 over the live count. `state_select` already copies block j of anything, so no kernel changes.

Alternatives: the accept kernels write j + 1 too (changes two kernels and their checks); the recurrence reads j and adds 1 (wrong in the first round).

### D2. One state and one log per GDN layer

The arena holds one state and one log (`gdn_log`, room for 8 rows whatever K is). The conv history keeps its slots, since `gemv_gdn_in_proj_m<M>` writes one
window per row, and so do the PLE history blocks.

### D3. The fold is a separate launch list

`bind_state_fold` runs `gdn_state_fold` for every GDN layer. It is not part of the round: there the next round applies the log for free. It leaves the count as it was, so a
round after it would apply the updates twice; whoever speculates again sets the count to 0 first. Only the check runs it today.

A run that finishes inside a batch of 8 rounds replays the rest of the batch, and those rounds still advance the state, as they do now. So the state can be continued from only when the
last round replayed was a live one. `generate` ends there and never reads it.

### D4. The real-weights check runs two passes

With one pass the count is always 0 when the recurrence reads it, so a wrong count, or a log bound to the wrong layer, would pass. For each j in 0..K the check now:

1. runs a pass, selects j, applies the log, compares every GDN state, conv history and PLE history with plain decode's after j + 1 steps, then runs plain steps as today;
2. from the same start, runs the pass, selects j, runs a second pass at the next position on the prompt's tokens, compares its rows' logits with plain decode's, selects K − j, applies the log and compares
   the states and histories again.

Two controls must differ: no select (today's), and a second pass with the count set to 0.

## Risks / Trade-offs

- [The log's or the count's wiring is wrong but tokens still match on one prompt] → D4's bitwise state compare at every j, and the token ids on eight prompts.
- [A future plain step after a round forgets the fold] → the spec says it must run, the binder's doc comment says so, and the check's control shows the logits change.
- [The gain is smaller in the round than alone] → the paired traces decide the number in the docs. A round that is not faster stops the change and goes back to the user.
- [The second pass makes the real-weights check longer] → it reuses the loaded model and adds about one short prefill and one pass per j.

## Migration Plan

Nothing is stored on disk, so reverting the commit restores the slots.
