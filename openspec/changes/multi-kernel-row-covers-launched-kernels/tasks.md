## 1. Shared rows need every named kernel launched

- [x] 1.1 `estimate::Rows::push_shared(names, found, row)` appends and covers exactly `names` only when every one was found, and drops the row otherwise; the row's label covers nothing.
- [x] 1.2 `Ctx::push_shared` passes the entries `kernel()` returned: decode attention its split and combine, the BF16 MoE path its gate/up and down, the F9 and composed paths the entries their lookup returned.
- [x] 1.3 Host test through `estimate::Rows`: after a split-only lookup the shared row is dropped and both attention kernels fail (with `push_shared` made to ignore `found`, the test fails); a shared row labelled `attn_decode_combine` leaves that kernel failing (with the label made to cover, the test fails).

## 2. Verification

- [x] 2.1 GB10: with the `attn_decode_combine` lookup made to fail, Llama 3.1 8B `verify` exits non-zero with no shared row and failing rows naming `attn_decode_split` and `attn_decode_combine` (at `0d001fd`).
- [x] 2.2 GB10: the four shipped plans pass with no unchecked kernel: Llama 3.1 8B, Qwen3-30B-A3B BF16 (BF16 fused `moe layer` row), Flash Next NVFP4 (F9 `moe layer` row) and Qwen3-30B-A3B NVFP4 (no shared MoE row), at `0d001fd`: 51, 35, 21 and 30 rows.
