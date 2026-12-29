# Proposal: time the MoE decode layer over at least 16 expert sets

## Why

`verify --bench` times the MoE decode layer over disjoint expert sets, so that each launch reads its weights from DRAM as a
decode step does. It uses as many sets as make 3 x L2, which is 3 for Flash Next. That is too few: on a GB10, gate/up and
down take 124.1 us over 3 sets, 136.7 us over 16 and 138.2 us over 48. Reading the same 3 sets through new addresses in
every round keeps most of the difference, so it is weights that stay in L2, which is looked up by physical address.

## What Changes

- The MoE layer rows (`moe layer` and `moe layer pdl`) rotate over at least 16 sets when the model has the experts for
  them, and still over 3 x L2.
- A row that reaches 3 x L2 with fewer than 16 sets says that some weights may stay in L2.
- The knowledge pack and docs record the new times, which older rows are too fast, and what limits these kernels.

## Non-goals

Changing any kernel, or how the other rows rotate.

## Impact

`src/moe.rs`, `src/verify.rs`, `tests/moe.rs`. No generated source changes.
