# Guard the drafter's inputs and close two gaps in its checks

## Why

The DFlash2 drafter's kernels read the anchor token and the position from device memory, so a replayed graph can hand
them values that no host check has seen. The two kernels that write the cache check the position. Attention does not, and
nothing checks the anchor, so a bad value there reads outside the cache or a token table. The engine is about to write
both values on the GPU. Two checks of the drafter can also pass a wrong result: the recorded comparison ignores the logits
of candidates both sides share, and the selector check accepts any token where the two best scores are close.

## What Changes

- `dflash_embed` and `dflash_select` treat an anchor outside the vocabulary as a row of zeros and read no table for it.
- Attention returns before reading the cache when the position is outside the model's.
- Attention leaves out a value that a row may not see, where it multiplied the value by a weight of 0. NaN there no longer
  reaches the row.
- A `sliding_window` under 8 is refused: a later row of a full block could not see its first rows.
- A recorded block whose context does not reach back over the whole window is refused.
- `verify --drafter` runs passes with bad anchors and positions, takes its context lengths and positions from the plan, and
  never uses the mask token as its anchor.
- The recorded comparison bounds the difference of shared candidates' logits.
- The selector check scores each token the kernel chose, after the one it chose before.

Expected effect on decode and prefill: none, since the engine does not call the drafter yet. The drafter's own pass should
not slow measurably; the whole pass is timed against `main`'s kernels, alternating in one process.

## Non-goals

- Windows shorter than a block.
- Connecting the drafter to `generate`.
- Making the kernels faster.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `block-drafter`: the shortest window, values hidden from a row, and what a kernel does with a bad anchor or position.
- `gpu-verification`: passes with bad device values, the selector and logit checks, and which recordings are accepted.

## Impact

`src/drafter.rs`, `src/drafter/{codegen,plan,recorded,reference}.rs`, `src/verify/drafter.rs`, `tests/drafter.rs`. No
published checkpoint or existing recording is refused.
