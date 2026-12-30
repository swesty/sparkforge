# Design

## Context

See proposal.md for the motivation. All evidence is in probes:SHA-1432-verify-width (README there); "screened" below means measured
on spark-1 with other models loaded. The width kernels must keep every row's one-token bits ("Rows are bitwise invariant in
the launch width"), so each decision keeps the order of every sum.

## Goals / Non-Goals

**Goals:** less time per pass at widths 5 to 8, and no width from 2 to 5 slower than today.

**Non-Goals:** a new numeric format or tile shape; new reference checks where today's bitwise ones already cover the kernel.

## Decisions

### D1. MoE width kernels: remove repeated work, not registers

The ticket's first idea was that registers limit how many blocks fit on an SM. That is wrong (screened): more blocks per SM is
slower, and a copy that only loads the weights takes as long as the real kernel (361 against 363 us at 8 rows). The same reads
alone reach 236 GB/s, so the time goes to work done once per row:

- Each row's activations were loaded again in every pass over a weight tile. A routed block now stages its K split's rows once.
  A model whose tiles do not fill whole blocks gets a region for each split (and, in down, each group) its block's warps reach.
- Each row decoded and scaled the NVFP4 weights again. They are now decoded once per tile and applied to every row.
- The shared expert ran `exp` and two divisions in f64 per row, and kept an f64 sum per row. Both now run in f32 first.
- Down reads all partial sums of a half tile together before it adds them, in today's order.
- Gate/up asks for enough shared memory that one block fits on an SM. Down keeps two, where one is 3 to 4% slower.

Rejected (screened): serving 1, 2 or 4 rows per pass over the weights (2.7 to 46% slower), splitting a group's rows in the
router, running the shared expert first, and ordering blocks by expert.

### D2. f32 first, with a vote

`mx8_dot_rows` keeps an f32 and an f64 sum per output and activation row, although real checkpoints never use the f64 one.
The new helper sums in f32 and tracks whether any chunk would have taken the f64 path or any sum passed 2^100. If any lane
saw one, the warp redoes its rows one at a time with today's helper. The bits are therefore today's in both cases. The shared
expert and all MXFP8 projections use it. Alternative: drop f64 sums. That changes bits on extreme inputs, so no.

### D3. 64 output rows a block for long activation rows

A block reads its M activation rows from L2 once, so the more output rows it computes, the fewer times x is read. With f32-first sums the
registers allow it. For the 6,144-long projections (`gdn_out_proj`, `qsa_o_proj`), 16 warps of 4 rows with x staged 512 columns at a
time was the fastest shape screened at widths 3 to 8 and even with `main` at 2. Change against `main`'s kernel, in us (spark-1, shared GPU, 2026-12-29):

| width | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| 16 warps x 4 rows, tiles of 512 | +0.1 | -1.3 | -2.7 | -5.0 | -10.0 | -20.9 | -30.5 |
| 8 warps x 1 row to width 5, x 2 from 6, x through L2 | +1.6 | -0.2 | -2.1 | -3.7 | -8.1 | -19.3 | -28.9 |

A tile of 512 columns is one 16-column chunk per lane, so each lane's chain keeps the one-token order; 256 changes the bits. The shape leaves 40
blocks for 48 SMs, and still wins because the kernel is limited by memory, not by SMs. `gdn_in_proj` and `qsa_in_proj` (K 2,560) keep one row per
warp: more rows cost registers there and x is short. `gdn_in_proj` keeps it at any K, because its epilogue holds one channel's
convolution state per warp. The planner takes the shape from K 4,096; no K between 2,560 and 6,144 was run.

Timed alone the shape ties with `main` at width 2. In a chained pass (see D8) it is 1.3 to 2.8 us a layer slower there, and one row per warp with x staged
whole is as fast as `main`. So the shape applies only where whole staging fits fewer than 3 blocks on an SM, which is from width 3.

### D4. Recurrence: log each token's update and fold later

A verify pass runs before it is known how many tokens will be accepted, so today's flow stores a full state after each token.
Three layouts, screened per layer at 5 tokens:

| layout | time | state read and written |
|---|---|---|
| M launches, a state slot per token (today) | 111.4 us | 31.5 MB |
| one launch, a slot per token | 94.0 us | 18.9 MB |
| one launch, log and fold (chosen) | 45.2 us | 6.3 MB |

A token's update is `h = e h + d k`, with one e per head, a k of 128 and a d of 128. The launch logs those (49 KB a token
for 48 heads) and the stored state stays the one before the pass. The next launch first applies the first `accepted` log
entries, stores that state, then runs its own tokens in registers. The fold does the same operations in the same order as the kernel's own
update, so the state has the bits that `accepted` one-token launches would leave.

- **One log buffer, in place.** Each value head logs its own copy of k although three heads share a key, so a block only
  overwrites what it alone reads, and the same launch can be replayed each round. Sharing k would take 33 KB a token but two buffers that
  swap every round.
- **`accepted` is read from device memory**, because the accept kernel writes it there.
- **The log's layout does not depend on M**, so rounds of different widths can follow each other.
- **`gdn_state_fold`** applies the log without new tokens. Whatever reads the state outside a pass runs it first.

The speculative engine now reads slot i and writes slot i + 1, then copies the accepted slot back. Moving it to this layout replaces
the copy and M - 1 of its M + 1 state slots. That is the engine's change to make once its branch merges.

### D5. Router: a warp per row

M is at most 8 and a router block has 8 warps, so warp m ranks row m. Its groups are its lanes' own keys, which need no
shuffles: the threshold is the top-k-th largest lane maximum, so at most top-k lanes hold a candidate. The candidates go
where the row's activations were staged. The keys, the tie rule and the order of the softmax sum are unchanged. The plan gives
each row a region that holds its activations or its most possible candidates, whichever is larger, so one algorithm covers every shape;
for Flash Next the activations are larger and the shared memory stays as it was.

### D6. HyperConnection: sum all tokens together

`warp_sum` takes 5 dependent shuffles per value. Recursive halving sums V values (tokens, times streams in the up kernel) in
V/2 + V/4 + ... shuffles, and each value keeps the same addition tree. The up kernel's gated sum compiles to one fused
multiply-add with an approximate reciprocal; once the gates live on other lanes, that has to be written out to keep the bits. A lane
hands in one value per sum, so a mixer with more than 32 sums a warp (streams times tokens) gets no width plan and a note instead. The
projections gain nothing from this, so they keep `warp_sum`'s order of work.

The down kernel gains little from its sums. At 8 tokens two weight rows per block, which halves the reads of the activation rows, takes 29.4 us against
31.3; at 5 it gains nothing. On spark-5 (2026-12-29) two rows, with every token's streams loaded ahead, took 29.2 us against 31.1 at 8
tokens, 28.4 against 28.6 at 7, and 27.1 against 26.4 at 6. Width 8 takes it.

### D7. Any width that does not gain keeps today's kernel

If the spark-5 run shows a new shape slower than today's at some width, the plan keeps today's shape there, and the playbook records
the numbers.

### D8. Shapes are judged in the chained pass

Kernels of a pass overlap, so one that is faster alone can slow the pass (measured for the drafter, probes:SHA-884-pass-pairs). `chain` in
probes:SHA-1432-verify-width runs 48 layers' width kernels as one graph, `main`'s against the change's in one process, and puts one kernel back at a
time. A kernel that slows the pass falls under D7. The probe also showed that the f64-capable second pass over a row (D2), unrolled as in the
one-token kernel, held `gdn_in_proj` at 98 registers where `main`'s takes 64. Its loop is no longer unrolled, and the main loop unrolls 2 chunks for one row per
warp in place of 4. A lane adds its chunks in the same order at any unroll, so the bits do not change.

## Risks / Trade-offs

- [Bits that depend on the compiler, as in D6] -> the bitwise row checks run at every width from 2 to 8.
- [A reader of the GDN state forgets the fold] -> the log and the fold are in the manifest entry's description, and the check in D4
  covers every accepted count. `generate --mtp` on `main` runs the other width kernels, but not this one.
- [The f64 fallback is rarely run] -> crafted rows that need it are checked against the one-token kernel.
- [Conflicts with the open speculative-decoding branch] -> entry names and arguments of existing width kernels stay as they are.

## Migration Plan

The change adds entries and alters only `_m<M>` sources. Reverting it restores the old kernels; nothing is stored on disk.
