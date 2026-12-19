# Tasks

## 1. Packer

- [x] 1.1 Add the host packer and unpacker for one matrix (rows, row table, escapes; per-row limit 64; fixed table of one entry per 512 weights) and verify with `cargo test`: round trip on every exponent, zeros, negative zeros, subnormals, infinities and NaNs; base chosen as the fullest window; both overflow errors name the tensor and the option

## 2. Planner and option

- [x] 2.1 Add `--bf16-storage <checkpoint|bf12>` to `plan`, `emit`, `verify` and `generate`, and plan `lm_head` of a hybrid model as packed when it is BF16 and untied; verify with `cargo test`: the default plan is unchanged byte for byte, Flash Next's head reads 955.5 MB per token with the option, a tied head and a model with no eligible linear each get a plan note, and a K that is not a multiple of 512 fails naming the linear
- [ ] 2.2 Document the option in `docs/performance.md` and the README's option list, and verify the documented command prints the packed plan

## 3. Loader

- [x] 3.1 Add the three piece kinds to the load plan and pack while loading; verify with `cargo test` on the tiny hybrid checkpoint: the planned bytes equal the allocated bytes, the read-back check unpacks to the stored tensor, and a planted over-limit row fails the load with the tensor's name

## 4. Kernel

- [x] 4.1 Add the `GEMV_BF12` template and generate it for a packed linear with the BF16 plan's launch shape; verify with `cargo test` that the manifest lists the packed arguments and the source holds no BF16 GEMV for that linear
- [x] 4.2 Bind the packed rows, row table and escape table in the engine's head stage; verify with the engine's binding tests
- [x] 4.3 Add the `verify` row (bitwise against the BF16 GEMV, planted escapes in the first and last columns and a row at the limit, a wrong base fails) and the `--bench` row timing both kernels on the same weights; verify with `cargo check --features cuda` in CI
- [ ] 4.4 Run `sparkforge verify <flash next config> --bench --bf16-storage bf12` on a GB10 and record the host, CUDA version, register count, resident blocks per SM and both kernels' numbers with `tools/save-run.sh`

## 5. Step measurement

- [ ] 5.1 Run `generate` on Flash Next with the option on a GB10 and verify the greedy token ids equal the run without it
- [ ] 5.2 Run the paired 4K decode step series against main (six pairs, `paired.py`) and record the result, gain or not, in the PR and `runs/progression.md`
- [ ] 5.3 Add the measured rows and the 2026-12-18 lookup to `knowledge/playbooks/gemv-m1.md` and verify `cargo test --test knowledge` passes

## Workflow follow-up

- Archive the change with `openspec archive add-bf12-weight-storage` after the PR merges.
- Decide whether `bf12` becomes the default once task 5.2's result is in.
