# Design

## Context

See proposal.md for why. What the design rests on:

- **Code:** after a block, the drafter's `candidate_ids`, `candidate_logits` (7 rows of 16) and `selector_hidden` buffers keep their values until the next block.
  `dflash_select` keeps its scores in shared memory only, but the CPU reference already computes the same scores from those buffers and the
  checkpoint's codebooks (`drafter::reference::ranked`).
- **Code:** `Pass::context` sends one row through the prompt's GEMMs and 2 to 8 rows through GEMVs. The two may differ in the last bits.
- **Measured** (sparkforge-probes `SHA-1545-draft-count-rules`): greedy output is the same at every count, and two runs that start a round at the same
  position accept the same drafts (1,484 of 1,484 positions). So the accepted count belongs to the position, not to the run.
- **Measured** (same place): saved rounds give the accepted count at only 1,004 of 3,064 positions, and the present replay draws the rest from nearby rounds.

## Goals / Non-Goals

**Goals:** scores and accepted counts at every position, so that any rule can be replayed without guessing. No change to what `generate` runs.

**Non-Goals:** a fast recording. The blocks are launched one by one, with host reads between them, so its times mean nothing.

## Decisions

**D1. Record beside plain decode, not beside rounds.** A block runs before every plain step, from the pending token, and the step's context follows it.
Rounds visit only the positions their own count leads to, about a third of them. A replayed rule lands on others, and would need both the scores and
the accepted count there. *Alternative:* save the scores of the rounds of a 7-draft run. It needs one round a batch and leaves the replay guessing.

**D2. Compute the scores on the host from the drafter's buffers.** No kernel changes, and the reference that `verify` already trusts does the
arithmetic. Each draft is held to those scores, so a buffer read at the wrong time fails the run. *Alternative:* have `dflash_select` write its scores. An
engine that chooses the count needs that, and the replay should say first whether it is worth it.

**D3. A run of its own, not a part of `compare_runs`.** Recording appends contexts past the prompt to the drafter's ring, which would overwrite
positions that the rounds after a long prompt still read. The ring is not in the arena that `compare_runs` restores. Each prompt therefore starts from
its own ingest. The small-checkpoint check runs its rounds from a second ingest, token by token, which repeats bit for bit.

**D3a. Append each step's context through a round's kernels.** The first version used the decode step's own context program, which takes one row, and the
small-checkpoint check failed: one recorded block a shape differed from the round there (sparkforge-probes `SHA-1545-draft-scores`,
`logs/small-check-1.out`). The recording appends k + 1 rows, the step's first and old ones after it, which the next block overwrites.

**D4. Save all 16 scores, not a chosen measure.** The lead over the second candidate, a softmax and a product over the block can all be computed later. Seven rows of
16 numbers at 5,362 positions are a few megabytes of JSON.

**D5. What the replay charges a score rule.** It must draft 7 before it can choose, then verify fewer. A whole draft pass takes about the same at 2 and at 8
block rows (measured, `runs/2026-12-29-SHA-884-pass-pairs-4`: 5.81 and 6.33 ms, medians of 30), so drafting all 7 costs at most about 0.5 ms a round. The choice also
needs a host read between two captured graphs each round. That cost is not measured, so the replay reports the gain at 0, 0.25, 0.5 and 1 ms.

**D6. The rule for going on.** Fixed before the data exists: build the score rule if its replayed gain over a fixed 5 at 0.5 ms a round is at least 4%, about twice
the recent-acceptance rule's. Below that, choose between the recent-acceptance rule and a fixed count with the user.

## Risks / Trade-offs

- [A plain step's streams differ in their last bits from a verify row's, so a recorded draft could differ from a round's] → task 3.1 compares the accepted counts
  with saved rounds at shared positions and reports any that disagree.
- [`main` may have changed the text since the saved rounds: 6 of the 8 short prompts now differ from builds before 2026-12-30] → where a prompt's output
  differs, its saved rounds are not compared. The series also runs 7 drafts with the same build, whose rounds always can be.
- [8 short prompts are few to fit a rule on] → every rule is fitted without the prompt it runs on, uses at most two fitted numbers, and is also replayed on
  the 6 long prompts, which no fit uses.
