# Design

## Context

The down kernel computes y = W · norm(combine(state, block)) for N = 324 rows of K = streams × hidden = 10,240 BF16 weights (6.64 MB). Until this change, a (row block, stream) grid gave each CTA one stream's 5 KB slice of eight rows. That meant:
- 41 CTAs per stream each recomputed that stream's combine and grouped RMSNorm;
- the last CTA of each row block summed four stream partials through f32 scratch and a u32 arrival counter.

The decode graph captures every launch behind a programmatic edge (PDL), so a kernel may load data that no earlier kernel in the step writes (its weights) before `griddepcontrol.wait`. For motivation and measured costs, see proposal.md (Why).

## Goals / Non-Goals

**Goals:**
- Read each row's 20 KB as one contiguous stream, issued before the PDL wait.
- Remove all cross-CTA state from the down kernel, so a launch needs no prepared scratch.

**Non-Goals:**
- Tuning the block size per model beyond `hidden / 8`.
- Moving the normalization out of the kernel.

## Decisions

**One CTA per row, `hidden / 8` threads, thread t owning chunk t of every stream.**
- With 320 threads, each thread holds one 16-byte chunk of each of the four streams' slices of the row: four `uint4` registers, loaded before the wait.
- A thread's chunks sit at a fixed offset within each stream, so the block-output chunk it needs is the same for every stream and is read once, and the per-stream sums of squares need no dynamic indexing.
- All four streams' sums reduce in one barrier.
- Alternatives measured in the spark-5 prototype, median µs per launch:
  - 640 threads (two chunks each): 30.32;
  - 1024 threads: 37.46, with one CTA per SM by registers;
  - 320 threads: 30.08.

**Normalize inside every CTA rather than in a pre-pass.**
- Every CTA re-reads the state, block and FP32 norm weights from L2: about 60 KB per CTA, about 20 MB per launch, all L2 hits.
- A 4-CTA pre-pass plus a PDL-launched one-row GEMV measured 28.15 µs, against 28.81 µs for this kernel chained with PDL. That is within the prototype's run-to-run drift, and the pre-pass would add 97 launches per token, a new kernel with no planner op, and a second binding per mixer.

**Rounding.**
- Combine, norm and output rounding keep their definitions.
- Each stream's sum of squares is reduced in a different order than before (one chunk per thread, then warps in a fixed order), so rrms may move by an ulp.
- The f64 reference tolerance absorbs that. The order is fixed, so replays stay bitwise identical.

**Row 0 writes `state_out` and `normalized`.** Every CTA computes both; only CTA 0 stores them, as CTAs of row block 0 did before.

## Risks / Trade-offs

- [The extra L2 reads (about 20 MB per launch) compete with DRAM streaming] → measured in isolation: 228 GB/s against 213 for the old kernel. In the graph at position 4096 the step is unchanged: the kernel starts later relative to its predecessor, and the predecessor runs faster by about as much (proposal.md, Measured effect).
- [The one-row kernel fits 2 CTAs per SM (69 registers × 320 threads), the old one 3] → this does not explain the later start. `__launch_bounds__(320, 3)` (64 registers, no spills) gave 3 CTAs per SM and the same early start in the graph, so the bound is not part of this change.
- [`hidden` above 8192 no longer gets a down kernel (the old limit was about 24,320)] → no supported model is that wide. The planner leaves the op `planned`, with no source, rather than emitting a kernel that cannot launch.
- [Removing `partial`/`count` changes the kernel ABI] → the binding, arena and verify change in the same commit, and the manifest's argument list is checked against the binding at bind time.
