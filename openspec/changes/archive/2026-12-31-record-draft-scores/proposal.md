# Proposal

## Why

`generate --drafter` verifies the same number of drafts in every round. The best number depends on the text: 63.78 tok/s with a fixed 5 on the 8 short
fleet prompts, 66.58 if each prompt had its own best count (both measured on spark-5). A rule that follows recent acceptance would gain about 2% (estimated,
sparkforge-probes `SHA-1545-draft-count-rules`), and one that knew each round's accepted count beforehand 18%, which no rule can reach. The drafter's own scores
are known before the count must be chosen. Whether they predict acceptance well enough to be worth building on is unknown, because no run has saved them.

## What Changes

- A diagnostic run on a GB10 that saves, at **every** output position of a prompt, the drafter's 7 drafts, how many of them plain decode agrees with, and
  the selector's scores of each draft position's 16 candidates.
- It runs beside the existing comparison of rounds with plain decode, as an ignored test on the real checkpoints. A small-checkpoint check covers it.
- `generate`, the kernels and the captured rounds do not change.

**Expected effect on GB10:** none on tok/s from this change. It decides between two designs for the change that follows: a rule on the scores or a rule on
recent acceptance. It is measured by replaying both rules offline on the saved data, against the 63.78 tok/s of a fixed 5.

## Non-goals

- Choosing the count during a run, or any change to `generate`, its report or its defaults.
- Scores of the MTP layer's drafts.
- Saving scores above temperature 0.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `gpu-verification`: adds a run that records a drafter's scores and accepted counts at every output position.

## Impact

- Code: `src/verify/block_round.rs`, `src/verify/speculate.rs` (plain decode with a callback), `src/drafter/reference.rs` (the scores its selector already
  computes become readable), `tests/block_round.rs`.
- spark-5: one stop of the `:8112` lane, about 22 minutes for this change's four runs (estimated from the last series: 4.4 minutes a load with 8 prompts, 7.3
  with 14).
