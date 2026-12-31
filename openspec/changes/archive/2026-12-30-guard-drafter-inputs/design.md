# Design

## D1. A bad anchor becomes a row of zeros

The GPU cannot raise an error from inside a replayed pass, and the engine will look up the drafts' embeddings next. So a pass
with a bad anchor must still return tokens. An embedding and a predecessor row of zeros do that, and the f64 reference can
state it. Returning early from the kernels would leave the drafts of the round before in place.

## D2. A bad position stops attention, not the pass

Both attention kernels use the test the cache writers use (`has_positions`), before their first read of the queries or the cache. The
merge kernel then reads what the pass before left in the split buffers. Its output means nothing, and the top-k kernel
returns tokens for any logits, NaN included.

## D3. Hidden values are added separately

Only the first `rows - 1` positions of the window are visible to some rows and hidden from others. Both kernels stage those
values as zeros and add each to the rows that see it in a loop of its own, at most 7 positions in one split of each KV head.
A test of each weight in the main loop would run for every key of the window. The tensor-core product cannot test at all.

Alternative: require finite cache values in the spec. Rejected, since a NaN then moves to rows that should not see it, and
D3 costs nothing measurable: `main`'s kernels were at most 38 ± 10 us a pass faster (6 rows), where the same source compiled
again was 34 ± 18 faster (sparkforge-probes `runs/2026-12-30-SHA-1483-pass-pairs-2`).

## D4. How a read outside a table is shown

`verify` keeps one row before and one after both token tables, where anchors -1 and `vocab` point. A pass runs with large values
in those rows and again with their negatives. Every buffer must hold the same bits both times, and every kernel must match
the reference. For attention, the split buffers must keep the NaN they held: each split is written after the
cache is read, so an untouched buffer means the kernel returned first.

## D5. Tolerance of the recorded logits

From the recorded hidden states only `lm_head`'s product can differ. On GB10 all 16 recorded blocks give the recorded logits
exactly (sparkforge-probes `runs/2026-12-30-SHA-1483-recorded`). The bound is 1/128 of the row's largest logit, the most one BF16
step can be, so that a sum that rounds the other way still passes.
