## Why

`moe_router`'s last CTA picks the top k experts in k serial rounds: each round is a block-wide maximum with two
block barriers, so Flash Next's top 10 take 2.21 µs of every router launch, 48 launches per decode step (measured
on spark-5, SHA-942 E4 phase stamps). A top k without serial rounds (SHA-942 E6) cuts that phase to 0.42-0.51 µs and
makes the decode step 0.063 ms faster under the paired-step rule (29 pairs, p(gain) 0.0023), with the same ids,
weights and greedy output.

## What Changes

- The last CTA keeps each thread's keys in registers, takes each group of 32 consecutive keys' maximum with warp
  shuffles, and sets a threshold at the k-th largest group maximum. Every key of the top k is at or above it, and at
  most 32 × k keys are. Each candidate's rank is the number of candidates above it, so the rank-r candidate is the
  r-th selected: the same ids in the same order as k rounds of a maximum.
- The router's static shared memory changes: the per-warp maxima (`best[WARPS]`, 8 bytes each) go, and the group
  maxima (8 bytes per 32 experts), the threshold (8 bytes) and a candidate count (4 bytes) come in. The planner's
  per-block check and its scenarios follow, and it rounds the static part up to 16 bytes rather than 8, since the
  staged x (a `uint4` array) starts on a 16-byte boundary after it.

## Capabilities

### Modified Capabilities

- `kernel-planning`

## Impact

`src/codegen.rs` (`moe_router`'s top k), `src/plan.rs` (`moe_router_smem`), `tests/flash_next.rs` (the shared-memory
scenarios). The kernel-codegen requirement "The MoE router selects the top-k exactly" is unchanged: same key, same
ids in rank order, same weights.
