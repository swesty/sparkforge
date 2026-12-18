## 1. Router

- [x] 1.1 `moe_router`'s last CTA selects the top k by a group-maximum threshold and a parallel rank (`src/codegen.rs`)
- [x] 1.2 `moe_router_smem` counts the new static shared memory (`src/plan.rs`), and the shared-memory scenarios in
  `tests/flash_next.rs` use the new numbers

## 2. Verification

- [x] 2.1 `cargo test` passes
- [x] 2.2 `verify` passes on spark-5 with the router's tie, normalization and counter-reset checks
- [x] 2.3 The paired 4K decode step on spark-5 shows a gain (sparkforge-probes `SHA-942-moe-router/`, series `e6r29`)
