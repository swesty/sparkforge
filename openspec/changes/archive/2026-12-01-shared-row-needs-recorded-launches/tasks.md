## 1. Shared rows need recorded launches

- [x] 1.1 `estimate::Launches` records an entry when its launch result is `Ok`; `Rows::push_launched(names, launches, row)` takes the record and pushes the row only when every name is in it.
- [x] 1.2 `verify::run` owns the record and `Ctx` holds a reference; decode attention, BF16 MoE, F9 MoE and composed MoE record every launch of a kernel their shared row covers, and `Ctx::push_shared` takes the record as evidence.
- [x] 1.3 Host test through `estimate::Rows`: both attention kernels found, only the split's launch recorded, the shared row is dropped and both kernels fail; with both recorded, nothing fails; a second shared row without launches of its own is dropped. With `record` counting failed launches, or `push_launched` leaving the record in place, the test fails.
- [x] 1.4 A dropped shared row adds a failing row for each kernel without a recorded launch; host test: seq 1 records both and pushes, seq 1000 records only the split, and `attn_decode_combine` fails for seq 1000 (with that failing row removed, the test fails).
- [x] 1.5 A launch error of a kernel behind a shared row stops `verify` with `launching <entry>` in the error (`verify::launched`).
- [x] 1.6 Each shared-row case opens with `Launches::case()`: each decode attention sequence length, and each MoE path after its lookups. Host test: a case that launches both kernels and ends without its row, then a split-only case: the row is dropped and `attn_decode_combine` fails (with the guard's drop or its open not emptying the record, the test fails).

## 2. Verification

- [x] 2.1 GB10: with `attn_decode_combine` found but its launch skipped, Llama 3.1 8B `verify` exits non-zero with no shared row and failing rows naming `attn_decode_split` and `attn_decode_combine` (at `a886f08`: exit 1, a combine row per case and the split unchecked).
- [x] 2.2 GB10: the four shipped plans pass with no unchecked kernel: Llama 3.1 8B, Qwen3-30B-A3B BF16, Flash Next NVFP4 and Qwen3-30B-A3B NVFP4 (at `a886f08`: 51, 35, 21 and 30 rows).
- [x] 2.3 GB10: with the `attn_decode_combine` launch made to fail, Llama 3.1 8B `verify` exits non-zero with an error naming `launching attn_decode_combine` (at `a886f08`: `CUDA_ERROR_INVALID_VALUE`).
- [x] 2.4 GB10: with the `attn_decode_combine` launch skipped only in the seq 1000 case, Llama 3.1 8B `verify` exits non-zero with a failing `attn_decode_combine` row for seq 1000 after the earlier cases passed (at `a886f08`: exit 1, one check above tolerance).

Runs: (sparkforge-probes `runs/2026-12-01-SHA-919-a886f08-*`).
- [x] 2.5 GB10: with the seq 37 case continuing without its row after launching both kernels, and seq 1000 skipping the combine launch, Llama 3.1 8B `verify` exits non-zero with a failing `attn_decode_combine` row for seq 1000 (at `4398bf5`; without the case guard the seq 1000 shared row is pushed and fails only on its numeric error). The four shipped plans pass again at `4398bf5`: 51, 35, 21 and 30 rows (`runs/2026-12-01-SHA-919-4398bf5-*`).
