## Why

codex-review approved the MoE decode router and layer with five follow-ups:

- `moe_down`'s shared memory was not checked against the target. (The block-limit checks added since then already cover it; this change adds the boundary test.)
- The fused BF16 down summed each lane's weighted partials across slots before the warp reduce, so strong cancellation inside one slot (lane partials of ±2^30) rounded away another slot's 1/8.
- The router's repeat-launch check used the same input and output buffers twice, so a lost counter reset could pass on the first launch's selection.
- The whole-layer bench repeated one input over the same expert buffers, so a small working set could be timed from L2 and replace the per-expert timings in the decode estimate.
- A hybrid plan with the router generated but no MoE layer dropped `moe_route_topk` from the manifest instead of listing it as planned.

## What Changes

- `moe_down` reduces each slot's dot across the warp before weighting and adding it, slots in order.
- The router check runs x and then -x with the counter carried over, sets logits, ids and weights to sentinels before each launch, and checks each launch against its own reference and the counter after each.
- The layer bench rotates disjoint expert sets: each set has its own router copy, with the selected rows swapped into the set, plus copies of the experts' bytes and of the shared expert. It uses enough sets to rotate 3 × L2 when the experts allow it. With fewer, the timing is reported as L2-resident and left out of the estimate.
- `verify` checks the BF16 down's reduce order with a cancellation fixture.
- With no layer, `moe_route_topk` falls through to the `planned` listing.

## Impact

- Specs: kernel-codegen, gpu-verification, kernel-planning (MODIFIED and ADDED).
- Code: `src/codegen.rs`, `src/verify.rs`, `tests/plan.rs`, `tests/flash_next.rs`.
