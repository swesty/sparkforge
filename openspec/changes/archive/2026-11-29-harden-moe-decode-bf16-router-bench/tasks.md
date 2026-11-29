## 1. Planning and codegen

- [x] 1.1 Host test: Qwen3-30B-A3B's BF16 fused layer at 12,288 B per block, and no layer with a note at 12,287 B.
- [x] 1.2 `moe_down` reduces each slot's dot before weighting it.
- [x] 1.3 `moe_route_topk` stays `planned` when no layer is emitted, with a host test on the MXFP8-routed variant.

## 2. Verification

- [x] 2.1 Router check: x then -x with the counter carried over, sentinels before each launch, each launch against its own reference, counter 0 after each.
- [x] 2.2 Layer bench over rotating disjoint expert sets reaching 3 × L2, else reported L2-resident and left out of the estimate.
- [x] 2.3 BF16 down reduce-order fixture (±2^30 lane partials in slot 0, 1/8 from slot 1).
- [x] 2.4 GB10: `verify --bench` for both MoE models, a top-1 and a 4-expert top-1 variant, the composed layer, and the reset and reduce-order mutations failing.
