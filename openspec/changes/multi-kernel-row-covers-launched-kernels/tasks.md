## 1. Coverage only from successful lookups

- [x] 1.1 `Ctx::push_covering` takes `&[&KernelEntry]` from `kernel()`; decode attention passes its split and combine entries, the BF16 MoE path its gate/up and down entries, and the F9 and composed paths the entries their lookup returned.
- [x] 1.2 Host test: through `estimate::Rows`, a shared row covering only `attn_decode_split` leaves `attn_decode_combine` with a failing row.

## 2. Verification

- [x] 2.1 GB10: with the `attn_decode_combine` lookup made to fail, Llama 3.1 8B `verify` exits non-zero with a failing row naming `attn_decode_combine` (and one for `attn_decode_split`; no shared row).
- [x] 2.2 GB10: Llama 3.1 8B, Flash Next and Qwen3-30B-A3B BF16 `verify` pass unchanged (51, 21 and 35 rows, none unchecked).
