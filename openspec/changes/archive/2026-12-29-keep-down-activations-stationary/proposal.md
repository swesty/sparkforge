# Proposal

## Why

`gemm_moe_down_fp4` takes 8.6 to 8.8 ms of the 17.1 to 17.4 ms Flash Next's grouped routed experts need for a
16,384-token prefill layer on spark-5 (probes:runs/2026-12-29-SHA-1455-r1-base and -r2-base). Its blocks cover one
128-column N tile each, so every block of an N group gathers the same rows' activations from memory again. A prototype
that copies 64 rows' activations into shared memory once, then walks the group's N tiles over them, was faster in both
rounds measured.

## What Changes

- A `down` block keeps 64 rows' whole activations in shared memory and walks all N tiles of its N group, streaming only
  weights through 2 stages. An M-tile of 128 rows becomes two blocks.
- The planner chooses this form only where two such blocks fit on an SM. Flash Next's (K = 640) need 43,776 B each,
  within the 50,176 B limit. Inkling 2 mini's (K = 1,152) would need 62,208 B, so it keeps the current kernel and group.
- With the new form, the N group is the largest of at most 5 N tiles whose accumulator slice fits a third of the L2, not
  half: 5, 5, 4 and 2 N tiles at 2,048, 4,096, 8,192 and 16,384 tokens, in place of 20, 10, 5 and 2.
- `sparkforge plan` prints which form `down` uses.

Expected effect on GB10, from the prototype (`verify --bench --moe-routes`, spark-5, median [range] in ms; 3 runs each at
4,096 and 16,384 tokens, 2 at 2,048 and 8,192; probes:runs/2026-12-29-SHA-1455-r3 to -r7):

| tokens | `down` now | `down` stationary | group, now and new |
|---|---|---|---|
| 2,048 | 2.45 [2.43-2.46] | 2.04 [2.03-2.05] | 20, 5 |
| 4,096 | 3.31 [3.26-3.36] | 2.66 [2.64-2.70] | 10, 5 |
| 8,192 | 4.99 [4.95-5.03] | 4.30 [4.23-4.37] | 5, 4 |
| 16,384 | 8.67 [8.48-8.71] | 8.08 [8.07-8.08] | 2, 2 |

At 16,384 tokens the layer went from 17.02 to 16.48 ms, which is about 26 ms over 48 layers by arithmetic. The final commit is measured the same way, against `main` in one session.

## Non-goals

- `gate_up`. Skipping its weight loads bounds their cost at 2.0 ms a layer at 16K, but bulk copies and prefetch did not
  recover any of it. The results go in the prefill playbook.
- What the kernels compute: no tolerance, quantization or accumulation change.
- A checkpoint time to first token, which would need the spark-5 vLLM lane stopped.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`: `down`'s shared memory and stages, when its activations are stationary, and the N group's share of L2.
- `kernel-codegen`: `down` reads each row's activations once per N group where the plan says so, and the example N groups
  in the compiled-plan check change.

## Impact

- `src/plan.rs`, `src/codegen.rs` (the grouped prefill template), `src/moe_prefill.rs` (launch grids), `src/main.rs` (the
  printed plan).
- Flash Next's plan and source change. Inkling 2 mini's plan gains one field and its source is rearranged; its tile, group
  and launch grid stay.
- Tests: `tests/moe_prefill.rs` and the pinned digests in `tests/bf12_storage.rs` and `tests/verify_rows.rs`.
- Docs: `docs/kernels.md`, `knowledge/playbooks/prefill-gemm.md`, `knowledge/playbooks/moe-grouped-gemv.md`.
