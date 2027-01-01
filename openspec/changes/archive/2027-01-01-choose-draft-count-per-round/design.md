# Design

## Context

See proposal.md for the motivation. Labels: **code** is what `main` at `d6eb91f` does, **measured** is a run on spark-5, **replayed** is an offline estimate on
measured rounds, **unverified** is an inference.

- A round is one captured graph: block draft, verify at k + 1 rows, accept, state select, context. The host replays 8 at a time and then reads the result ring (code).
- Every per-row buffer of the verify pass is keyed by its width, so passes of two widths would not share state (code). The recurrence log is the exception: it
  has 8 slots at every width (code).
- Mean round times at 3, 4, 5 and 6 drafts are 50.0, 53.7, 57.4 and 61.5 ms (measured, `SHA-884-generate`). At 2 it is 46.2 ms (measured,
  `SHA-1545-draft-scores`). The 7-draft time, 65.9 ms, came from a run that shared the CPU and is not citable; task 3.2 replaces it.

## Goals / Non-Goals

**Goals:**

- Know what a host decision in every round costs before anything depends on it.
- The same tokens as plain decode at temperature 0, and the same output for the same seed above it.
- No change to the launches, the speed or the output of a fixed count.

**Non-Goals:**

- Sharing buffers between widths for `--mtp`, which has one width a run.

## Decisions

### D1. The next round's drafts end each graph

The count must be known before the verify pass and depends on the drafts. So with `auto` a graph runs verify, accept, select and context, and then drafts the next
round's 7 tokens with their confidences. The first drafts come from a small graph of their own after the prompt. Each round is then one replay and one read.
The drafts made after the last round are wasted, about 6 ms a run (a draft pass takes 6.33 ms, measured).

*Alternatives.* Two graphs a round (draft, then the rest) also need one read, but replay twice. A CUDA conditional node could choose on the device with no read
at all; whether it works with these captured graphs and what it costs on GB10 is unverified, so it stays the fallback.

### D2. The host reads the round's record after every round

After each replay the host reads the ring slot (count and tokens), the finished flag and the 7 confidences, under 100 bytes. Batches of 8 have no purpose here,
because the host already waits every round. Reading the tokens too keeps the rule's running rate exact and stops the run at its last round.

The cost is the time the GPU idles between two replays (unverified, assumed 0.5 ms). Replayed gain over a fixed 5 on the short prompts: +7.5% at 0.5 ms, +6.6% at 1,
+4.7% at 2, +3.8% at 2.5. **Work goes on only if the measured cost is at most 2 ms.** Above that it stops and the result goes to the user, with the conditional
node as the alternative.

### D3. Four counts: 2, 4, 6 and 7

Replayed at 0.5 ms a read:

| counts | 8 short prompts, over a fixed 5 | 6 long prompts, over a fixed 6 |
|---|---|---|
| 2, 4, 7 | +7.4% | +6.5% |
| 2, 4, 6, 7 | +7.5% | +7.1% |
| 3, 6 | +4.5% | +3.3% |

All seven counts gain no more than four on the short prompts. Each count costs a verify width to compile (3, 5, 7 and 8 rows) and a graph to capture.

### D4. One set of buffers, sized for 8 rows

With `auto`, every pass binds its per-row buffers under the widest width, 8, and launches its own width's kernels on the first rows. The row stride is the same at
every width (code), so whatever one pass leaves is where the next one looks. A buffer whose size depends on the width's plan (the MoE groups) gets the largest.
Rows past a pass's width keep an older pass's values and must never be read; D7's check fills them to prove that.

### D5. An accept kernel per count

The accept kernels are compiled for one K (code): the greedy one stops at K, and the sampled one takes row K over all tokens. So `auto` generates one per count.
The ring's stride comes from the most drafts, 7, at every count. The draft table then holds a real draft in slot k instead of "no draft". Neither kernel uses it: the
greedy one never reads slot K, and the sampled one uses row K's candidate over every token (code).

A count chosen from the drafts' confidences and earlier rounds is fixed before the round's random numbers are drawn, so sampled output keeps the target's
distribution.

### D6. The rule

- Confidence c of a draft: its selector score less the log of the sum of the exponentials of the other 15 candidates' scores. That is the logit of its softmax share.
- Chance that the target accepts it, given that it accepted those before: `p = sigmoid(-0.5 + 0.7 c)`.
- Expected tokens of k drafts: `E(k) = 1 + p1 + p1 p2 + ... + p1...pk`.
- Take the k of 2, 4, 6 and 7 with the largest `E(k) - rate * T(k)`; the smaller one on a tie. `T` is a fixed table of round times from task 3.2. `rate` is
  tokens over table time so far, started as if 16 average rounds had already run at 0.064 tokens a ms.
- Near the end, no count above the smallest one that can spend the budget left.

The rule takes times from the table and never from a clock, so a run repeats exactly. The numbers are rounded from a fit on the 8 short prompts; replayed, they do as
well as a fit per prompt. Without them (`p` equal to the softmax share) the gain falls to +3.6%. A table 10% flatter or steeper moves it by at most 0.3 points.

A confidence that is not a number means broken state, and the run fails, naming the round.

### D7. What proves it correct

On the small checkpoint a check drives the counts from a list instead of the rule: every ordered pair of 2, 4, 6 and 7, after a round that accepted nothing, some and
all of its drafts. Before each pass it fills the rows past the pass's width with NaN or an invalid token. Output, taps and cache must equal plain decode's. On the
real checkpoint all 8 fleet prompts must equal plain decode with the rule itself.

## Risks / Trade-offs

- [The read costs more than 2 ms] → measured first (task 3), before the rule, the option and the report are written.
- [The gain is smaller on new text, because the counts and numbers were picked on the test prompts] → the 6 long prompts were not used to fit the numbers and
  gain 7.1%. The final run also reports them.
- [`auto` turns out slower on some prompt] → the report gives every prompt's result beside a fixed 5, and `--drafts 5` stays available.
- [Startup grows with four widths] → measured in task 3.2. If it grows by more than 60 s, tell the user, with the option to drop 6.
- [The restore script starts the lane with other settings than it had] → record the lane's command before the stop and compare it after.
- [Not merged by the evening of 2 January] → the demo uses a fixed 5.
