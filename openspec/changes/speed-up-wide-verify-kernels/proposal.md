# Proposal

## Why

In speculative decoding the model checks several drafted tokens in one pass. Going from 2 to 8 tokens doubles that pass's
time (33.2 to 66.8 ms over the kernels that have width variants), although each weight is still read once. Prototypes
show which per-token work causes it and remove much of it with the same output bits.

## What Changes

- **MoE layer.** The width kernels decode each NVFP4 weight once for all its rows, stage each block's activations once,
  and run the shared expert's sums and SiLU in f32, with f64 only for a value that needs it.
- **MXFP8 projections.** The same f32-first sums, and 64 output rows a block, over tiles of the activations, where the rows are long.
- **GDN recurrence.** New kernels `gdn_recurrence_m<M>` run a pass's M tokens in one launch. They read and write the state
  once and log each token's update. The next launch applies the updates of the accepted tokens. A new kernel
  `gdn_state_fold` applies them alone, for when speculation stops.
- **Router.** Each of the M rows is ranked by its own warp, all at once, not one row after another.
- **HyperConnection up and down.** The sums of all tokens are done together, with fewer shuffles.
- **`verify --bench`** times the routers on random weights. Today it times zero weights, where every score ties, and reports
  about twice the real time at 5 and 8 tokens.

No output bit changes. The one-token kernels' source does not change.

## Expected effect on GB10

Screened on spark-1 on 2026-12-29 (measured, but other models were loaded on its GPU, so these numbers are not for citing;
probes:SHA-1432-verify-width). A run on spark-5 alone is queued and sets the final choices.

| part of the pass | 5 tokens, before and after | saved per pass | 8 tokens, before and after | saved per pass |
|---|---|---|---|---|
| GDN recurrence, 36 layers | 4.01, 1.63 ms | 2.4 ms | 6.16, 1.98 ms | 4.2 ms |
| MoE layer, 48 layers | 6.4% less | 1.4 ms | 602.7, 531.2 us a layer | 3.4 ms |
| `gdn_out_proj` | 74.3, 70.4 us | 0.1 ms | 102.4, 72.6 us | 1.1 ms |
| `gdn_in_proj` without its convolution | 172.6, 167.2 us | 0.2 ms | 187.5, 168.6 us | 0.7 ms |
| router | 22.4, 18.4 us | 0.2 ms | 26.8, 18.4 us | 0.4 ms |
| `hc_up` and `hc_down_inject` | 31.5, 30.3 and 26.3, 25.2 us | 0.2 ms | 35.0, 31.3 and 31.3, 29.4 us | 0.5 ms |

The savings per pass are arithmetic: time saved per launch, times launches per pass. Together they are about 4.5 ms of the 55.4 ms
that the check took in a real 5-token round (SHA-775's profile, taken while the CPU was shared), and about 10 ms at 8
tokens. Folding the recurrence also ends the copy of one 3.1 MB state per layer after every round, which is not counted here.

It will be measured with `verify --bench --verify-rows 2,3,4,5,6,7,8` before and after in one session on spark-5, and
with a profile of a real speculative round.

## Non-goals

- Changing any output bit, weight format, expert routing or drafter.
- Widths above 8, and running fewer experts.
- The one-token kernels, although `mx8_dot` has the same f64 sums.
- Moving speculative decoding onto the folded recurrence. That code is on another open branch; this change ships and checks the
  kernels, as it does for every width kernel.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`: the recurrence gets a plan at each verify width; rows per warp and shared memory of two width kernels.
- `kernel-codegen`: the width-M recurrence, its log and the fold kernel.
- `gpu-verification`: checks for the new kernels, router timing, and the verify-step estimate.

## Impact

- `src/plan.rs`, `src/codegen.rs`, `src/verify.rs`, `src/estimate.rs`, `src/main.rs`.
- Tests: Flash Next's pinned source digests at verify widths, the width-plan tests, and GPU tests for the new kernels.
- `README.md`, `docs/kernels.md`, `docs/performance.md`, the `moe-grouped-gemv`, `gemv-m2-5`, `gdn-recurrence` and `hyperconnection`
  playbooks, and after the merge the capstone report.
