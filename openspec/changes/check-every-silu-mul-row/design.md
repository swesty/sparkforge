# Design

## D1. Launch the manifest's grid, not one row

The kernel finds its row from `blockIdx.y`, so only a launch of several rows exercises the row offsets. The buffers are
sized from the same grid that is launched, so the two cannot disagree.

## D2. Each row against its own largest value

The error is |gpu - ref| / (|ref| + 0.01 max|ref|). One maximum over every row would let the largest row loosen the check
for the others, more so with more tokens. Per row, the check on row 0 is the one it always was.

## D3. Rows past the first have their own random stream

`verify`'s checks share one stream. Drawing a row per token from it would change every later check's input with
`--prefill-tokens`. Row 0 still comes from the shared stream, so later checks see the inputs they saw before.

## D4. Time one row

`token_estimate_us` multiplies the `silu_mul` time by the experts per token, so it must be one row's time. The prefill
layer's shared-expert row already times the kernel over a whole chunk. The one-row launch is checked too, into its own
zeroed output: it is the shape decode uses, and a time for a launch nobody checked could belong to one that did no work.
