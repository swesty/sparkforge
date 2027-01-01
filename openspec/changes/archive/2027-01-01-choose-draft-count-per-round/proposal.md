# Proposal

## Why

`generate --drafter` verifies 5 drafts in every round, but the best count changes from round to round. The drafter's own scores say in advance how many drafts
are likely to be accepted: replayed offline on recorded rounds, a rule on those scores is 7.5% faster than a fixed 5 on the 8 short fleet prompts, at an assumed
0.5 ms a round for the host to read them. No run has measured that cost, so this change measures it first and builds the rest only if it is small enough.

## What Changes

- `--drafts auto`: each round verifies 2, 4, 6 or 7 drafts, chosen from the drafter's confidence in them. `--drafts 1` to `7` work as today.
- The drafter's selector also writes how confident it is in each draft.
- The report says how many drafts each round verified.
- `auto` becomes the default for the trained 8-row block. If the final measurement does not show it faster than a fixed 5 by more than 2%, this change is
  updated before it is archived so that the default stays 5.
- The recording run of `record-draft-scores` gets the three fixes its review asked for: rounds are compared by token and not only by count, a record names the
  head that scored it, and it says which score is the draft's.

**Expected effect on GB10:** 63.8 tok/s to about 68 on the 8 short fleet prompts (+7.5% at 0.5 ms a round, +4.7% at 2 ms), and about +7% over the best fixed
count on the 6 prompts of 4K and 16K tokens. These are offline estimates (sparkforge-probes `SHA-1545-draft-scores`, `results-count-sets.txt`), with the counts
chosen on the prompts they are scored on. Measured with `generate` on spark-5, `auto` and a fixed 5 alternating, in runs that shared neither the GPU nor the CPU.

## Non-goals

- A count that follows the scores of the MTP layer's drafts (`--mtp`).
- Choosing the count on the device. It is the fallback if the host's read costs too much, and would be its own change.
- Fitting the rule's numbers to a prompt while it runs, or an option to set them.
- Drafting fewer than 7 tokens in a round that verifies fewer.
- Faster kernels.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `speculative-decoding`: a round's draft count can follow the drafter's confidence, by default with the trained block; the report shows the counts.
- `block-drafter`: the selector reports its confidence in each draft.
- `gpu-verification`: checks for the confidences, for rounds whose count changes and for the cost of choosing; the recording run's three fixes.

## Impact

- Code: `src/drafter/codegen.rs` and `src/drafter/pass.rs` (confidence), `src/codegen.rs` (an accept kernel per count), `src/plan.rs`, `src/engine/arena.rs`,
  `src/engine/verify_pass.rs`, `src/engine/round.rs`, `src/engine/block_drafter.rs`, `src/engine/speculate.rs` (one graph per count over shared buffers),
  `src/speculation.rs` (the rule and the report), `src/main.rs`, `src/verify/`.
- `generate --drafter` compiles verify kernels at four widths instead of one, so it takes longer to start. How much is measured and reported.
- spark-5: one stop of the `:8112` lane of about 30 minutes for the first measurement (approved 2026-12-31), and a second one, which needs its own go-ahead,
  for the final one.
