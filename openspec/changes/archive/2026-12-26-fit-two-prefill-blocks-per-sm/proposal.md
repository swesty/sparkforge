# Proposal

## Why

Flash Next's routed experts take 21.46 ms of layer 47's 16,384-token prefill on spark-5, 4.7 times the 4.59 ms its
weights need at 262.6 GB/s, and about 1,048 ms over the 48 layers (run
probes:runs/2026-12-25-SHA-777-moe-prefill-layer-cycle5). SHA-1314's Nsight Compute profile found two causes that a
different block shape and instruction can remove:

- `gemm_moe_down_fp4` reads the row's token index again before every atomic add, because the compiler cannot keep a
  global load across an atomic, and `atomicAdd` compiles to `ATOM`, which returns a value nobody uses.
- Only one block of each GEMM fits an SM (84,992 B of shared memory, 148 to 152 registers a thread), so the tensor
  cores idle while that block fills its pipeline or runs its epilogue.

## What Changes

- `down` reads its rows' token indices once, before the first add, and adds with `red.global.add.noftz.bf16x2` (`RED`).
- The grouped plan sizes each block so two share an SM: at most 50,176 B of shared memory, so 2 pipeline stages at
  BM = 128 (43,008 B) and 3 at BM = 64 (46,592 B), in place of 4.
- The kernels are compiled for two blocks per SM (`__launch_bounds__(256, 2)`), at most 128 registers a thread.
- `gate_up`'s epilogue holds one f32 per element in shared memory in place of two. The gate warps write their values
  and the up warps replace them with SiLU(gate) x up. At BM = 128 the old layout alone took 67,584 B.
- The block-row rule (BM = 128 from 256 rows per expert, else 64) stays: BM = 128 was timed against BM = 64 with two
  blocks per SM, and design.md records the result.

The expected effect was 17.6 ms for the layer at 16K and 7.9 ms at 4K (SHA-1314's tested patch), and about 870 ms over
48 layers. It is measured with `verify --bench --moe-routes` on spark-5, main and the change in one session.

## Non-goals

- The router, shared-expert and route-table launches of the MoE layer (SHA-776, SHA-777).
- A Flash Next prefill that calls the layer.
- Any change to what the kernels compute: the quantized rows and the intermediate stay bitwise what they were, and no
  tolerance changes.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`: the grouped plan's shared-memory limit is the one that fits two blocks on an SM.
- `kernel-codegen`: the grouped GEMMs are compiled for two blocks per SM, and `down` reads its token indices before its
  first add and adds with a reduction that returns nothing.

## Impact

- `src/plan.rs` (`plan_moe_prefill`, `smem_for_blocks_per_sm`), `src/codegen.rs` (the grouped prefill template),
  `src/main.rs` (the plan's printed limit).
- Every config with a grouped plan gets a new plan and source: Flash Next and Inkling 2 mini.
- Tests: `tests/moe_prefill.rs`, `tests/fp4_mma.rs`, and the pinned digests in `tests/bf12_storage.rs` and
  `tests/verify_rows.rs`.
- Docs: `docs/kernels.md`, `knowledge/playbooks/prefill-gemm.md`.
