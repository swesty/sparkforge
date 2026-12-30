## 1. Kernels

- [x] 1.1 Drop `__restrict__` from every step input of the waiting kernels
- [x] 1.2 Replace `__ldg` on step data with plain loads, including the sparse attention's K/V row helper
- [x] 1.3 Add `tests/pdl_inputs.rs`; it fails on the old source

## 2. GB10 (spark-5)

- [ ] 2.1 `verify configs/qwen3.8-flash-next-nvfp4.json --bench --verify-rows 5` passes, in alternating pairs against main
- [ ] 2.2 The compiled waiting kernels lose their constant loads of step data, and the GPU tests pass
- [ ] 2.3 Decode tok/s does not regress (needs a stop of the spark-5 vLLM lane, asked for first)

## 3. Close out

- [ ] 3.1 Record the rule and the results in `knowledge/gb10.md`, `knowledge/playbooks/hyperconnection.md` and `docs/`
- [ ] 3.2 `openspec archive read-step-data-as-ordinary-memory`
