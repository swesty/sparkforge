# Design

## D1. One pre-pass per width, shared by both downs

Combining and normalizing do not depend on which output rows follow, so `inject` and `final` share `hc_down_pre_m<M>`.
Its grid is M × streams CTAs of hidden / 8 threads, and CTA (m, s) handles stream s of token m.

## D2. The bits stay equal by construction

- Each thread holds the same 8 elements of a stream as in the M = 1 kernel.
- Each sum runs in the same order: 8 elements, then `warp_sum`, then the warp totals in order; and for the projection
  the streams in order, then `warp_sum`, then the warp totals in order.
- The pre-pass writes BF16 values, and the old kernel also rounded to BF16 before it used them.

So `state_out`, `normalized` and `y` have the M = 1 kernel's bits for any data. `verify` checks it on random data.

## D3. Step inputs are not `__restrict__`

For a `const T* __restrict__` parameter nvcc emits `ld.global.nc`, which tells `ptxas` that the data is constant. In the
prototype `ptxas` 13.0.88 moved such loads above `griddepcontrol.wait`, and one check read stale data. A plain
`const T*` gives an ordinary load, which stays below the wait. Weights keep `__restrict__`: nothing in a step writes them.

## D4. One barrier in the row kernel

Each warp stores its total for all M tokens, one barrier follows, and thread m finishes token m. M is at most 8, far below
the 320 threads.

## D5. The verify row covers both launches

The row keeps the name `gemv_hc_down_*_m<M>` and times the pre-pass and the row kernel back to back. The verify-step
estimate reads that row, so it charges the full cost of the down with no change of its own.

## Alternatives

- **Load the next token's streams ahead of the current one's arithmetic.** Slower in the mixer than the plain split.
- **Keep one kernel.** The per-token cost is the repeated work itself, about 8 µs per token.
