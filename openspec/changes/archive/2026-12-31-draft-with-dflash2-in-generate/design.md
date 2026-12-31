# Design

## Context

See proposal.md for motivation. Starting facts, at main `710e990` (all code unless labelled):

- The drafter's `Pass` turns `tap`, `context` and `draft` calls into launches. The kernels read the anchor, its position
  and the context's first position from device memory, so a captured launch list serves every round.
- The MTP round is catch-up, drafts, verify, accept, select. The last three read only the pending token, the position and
  the drafts buffer from the first two.
- The verify pass runs at 2 to 8 rows, and every stage keeps its rows in a buffer of its own until the next pass.
- A mixer first adds the previous block's pending output to the streams and stores the sum. For the layer after a tap,
  that sum is what the drafter was trained on.

## Decisions

**D1. The context comes last in the round.** Order: draft, verify, accept, select, taps, context. The context rows are
the verify pass's own rows, at the positions it used. So after any round, and after the prompt, the drafter's cache holds
every position below P, and the first round needs no special inputs. MTP's catch-up must come first because it also
produces draft 1; the block needs no such row. The k - j rejected rows are written too, at P and above. The next
block has at least k + 1 rows from P, so it overwrites all of them before it reads any (the drafter's design D3).

**D2. The taps run after the verify pass, not inside it.** They read the sums that the verify pass keeps, so the verify
launch list is the same whichever drafter runs. The cost is reading 5 x (k + 1) x 20 KB again, 4 us a tap (measured).
A tap right before the PLE layer or after the last layer has no such sum and is refused.

**D3. The drafter reads and writes the target's buffers directly.** Its anchor is the header's pending token, its position
the header's position, its context position the first verify row's, and its drafts the verify pass's drafts. No launch
copies anything between the models.

**D4. The plan carries a draft count without an MTP layer.** `Plan::with_block_drafter(k)` marks a plan that already has the
verify width k + 1. The accept, select, row-position and PLE-row kernels, which were emitted with the MTP layer's, are
then emitted without it. A plan with `--mtp` gives the source it gave before, byte for byte.

**D5. Prompt context.** Chunks: while the chunk is captured, the stage after each tapped layer is followed by a tap of the chunk's
rows that lie in the prompt's last 2,048 positions; after the chunk, one context call appends them. Token by token: after
each step in that range, one captured graph taps and appends one row. Positions further back are never read by a block.

**D6. One admission.** The drafter's weights, buffers and largest host copy are added to the target's total, and the
load is admitted once, before CUDA starts.

**D7. Drafts are scored with the 4-bit head by default,** as MTP's are. `--mtp-draft-head off` uses the full head; vLLM does
too, so the acceptance comparison can be made with either.

**D8. The default is 5 drafts from a block of 8.** 8 rows is the block the checkpoint was trained with. On the fleet's 8 prompts
3 to 7 of its drafts gave 59.1, 62.4, 63.8, 63.4 and 61.7 tok/s on average. 4 drafts of a 5-row block gave 62.2, so a shorter block
gains nothing: its draft pass is 0.35 ms faster and it keeps 1% fewer tokens a round (measured: sparkforge-probes
`SHA-884-generate`).

**D9. Forced drafts in the check.** Random weights never draft what the target would say, so the small-model check would only see
rounds that accept nothing. The round is therefore also captured in two parts, and the check overwrites the drafts between
them with plain decode's next tokens, then a wrong one. Every accepted count from 0 to k occurs, and the emitted tokens, the taps and
the drafter's cache are compared with plain decode's.

## Risks / Trade-offs

- [Two CUDA modules in one graph] -> The overlapped draft pass is already checked that way; the check compares the captured round
  with the same launches one at a time.
- [vLLM's acceptance does not carry over] -> The comparison requires accepted tokens per round equal to vLLM's on the same prompts,
  within the run-to-run spread of vLLM's own runs. A wrong tap or position would show as a collapse to about 1. Measured over the 8 prompts
  as one pass, with vLLM's draft head and 7 drafts: 869 rounds, and vLLM's four passes took 826 to 876, so the condition holds
  (`best.py acceptance` in sparkforge-probes `SHA-884-generate`). A whole pass is the unit because vLLM's text, and with it one prompt's
  count, changes from pass to pass. With the default 4-bit head it is 878, 1% more, and the rounds are 4% shorter.
- [Another ticket is changing the MTP prefill] -> The drafter's prompt path is separate code and shares only the chunk runner.
