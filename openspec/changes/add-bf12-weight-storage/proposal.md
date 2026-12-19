# Proposal

## Why

A Flash Next decode step reads 2,746 MB of BF16 weights per token (`lm_head` 1,271 MB, the HyperConnection mixers
1,283 MB, routers 126 MB, PLE projections 66 MB), and batch-1 decode on GB10 is bound by DRAM bandwidth. A BF16
weight's exponent carries under 3 bits of information, so the same weights fit in 12 bits each with no loss, and the
step at 4K (33.3-33.5 ms on main) is still above SHA-916's 32 ms target.

## What Changes

- A run option, `--bf16-storage bf12` (default `checkpoint`), stores eligible BF16 decode matrices in a lossless
  12-bit form: each weight's sign and mantissa byte, plus a 4-bit exponent code against a per-row base. Code 15 is
  an escape whose exact BF16 bits sit in a per-row side table.
- The loader packs each eligible matrix while loading it and fails with an error naming the option when a matrix
  does not fit the side table.
- A 12-bit decode GEMV rebuilds the exact BF16 bits in registers and keeps the BF16 GEMV's lane ownership and
  accumulation order, so its outputs are bitwise the BF16 GEMV's.
- The planner counts the packed bytes for a packed linear.
- `verify` checks the packed GEMV bitwise against the BF16 GEMV and times it under `--bench`.
- This change makes one linear eligible: `lm_head` on the hybrid engine path, when it is not tied to the embedding.

**Expected effect on GB10.** `gemv_lm_head` reads 955.9 MB in place of 1,271.4 MB. A standalone probe at its launch
shape on spark-5 timed 3,660 and 3,834 µs for the 12-bit kernel against 4,890 and 4,918 µs for the BF16 kernel,
with bitwise-equal outputs (sparkforge-probes `SHA-916-decode-byte-budget/README.md` §5). In the decode graph the
expected saving is 1.1-1.3 ms per token, which is unverified. It will be measured with `verify --bench` on the new
kernel and a paired 4K decode step series against main (`paired.py`, six pairs).

## Non-goals

- Packing the HyperConnection, router and PLE matrices. They use other kernels and are untimed with 12-bit rows;
  each is a later change under SHA-916.
- FP8 or any lossy form of `lm_head`. It needs the correctness gate first.
- A tied `lm_head`: the embedding gather reads BF16 rows, so a tied head keeps its BF16 form.
- Prefill. The prefill path runs `gemv_lm_head` once and takes whatever storage the option selects.
- The dense BF16 path (`device_weights`, Llama 3.1 8B). Its head keeps BF16 storage in this change.
- Rows kept in BF16 beside packed rows (DGPP's raw rows). A matrix that does not fit fails the load.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `weight-loading`: a BF16 matrix can load in the 12-bit form, with its row table and escape table.
- `kernel-codegen`: a 12-bit BF16 GEMV whose outputs are bitwise the BF16 GEMV's.
- `kernel-planning`: the storage option, which linears it covers, and the bytes it plans.
- `gpu-verification`: the packed GEMV is checked bitwise against the BF16 GEMV and timed.

## Impact

- `src/main.rs` (the option on `plan`, `emit`, `verify`, `generate`), `src/plan.rs`, `src/load_plan.rs`, a new
  host packer module, `src/codegen.rs` (a `GEMV_BF12` template), `src/engine/binding.rs`, `src/verify.rs`.
- Device memory: the packed head takes 0.75 of its BF16 bytes plus 2 MB of row table and a fixed escape table.
- The format idea is DGPP's bf12 (github.com/HawkBearPig/dgpp, Apache-2.0). The layout and code are written for
  sparkforge's lane ownership; no DGPP code is copied.
- `knowledge/playbooks/gemv-m1.md` gains the measured rows and the lookup of 2026-12-18.
