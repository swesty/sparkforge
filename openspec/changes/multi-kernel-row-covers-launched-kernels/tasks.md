## 1. Coverage only from successful lookups

- [x] 1.1 `Ctx::push_covering` takes `&[&KernelEntry]` from `kernel()`; decode attention passes its split and combine entries, the BF16 MoE path its gate/up and down entries, and the F9 and composed paths the entries their lookup returned.
- [x] 1.2 Host test: through `estimate::Rows`, a shared row covering only `attn_decode_split` leaves `attn_decode_combine` with a failing row.

## 2. Verification

- [ ] 2.1 GB10: with the `attn_decode_combine` lookup made to fail, Llama 3.1 8B `verify` exits non-zero with a failing row naming `attn_decode_combine`.
- [ ] 2.2 GB10: Llama 3.1 8B `verify` passes unchanged.
