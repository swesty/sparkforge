# Tasks

GB10 runs go in `~/experiments/sparkforge-sha776` on spark-5, with the `vllm_qwen38_next` lane up and idle.

## 1. Host side

- [x] 1.1 Plan the MXFP8 tile, its grid and `group_n`, and note what it cannot cover. Verify: `tests/mx8_gemm.rs`.
- [x] 1.2 Host quantizer, its edge blocks and the decoded reference in `src/mx8.rs`. Verify: `tests/mx8_gemm.rs`.
- [x] 1.3 Generate the kernels for dense and hybrid models; other configs' source and plans stay byte-identical. Verify:
  the digest tests in `tests/verify_rows.rs` and `tests/bf12_storage.rs`.
- [x] 1.4 Checked host launches in `src/prefill.rs`. Verify: `cargo check --features cuda`.

## 2. GB10

- [x] 2.1 `verify` checks and timings, and `silu_mul`'s one-row launch. Verify: `verify --bench` passes at 4,096 and
  16,384 tokens.
- [ ] 2.2 No kernel spills registers. Verify: the driver's compile log or function attributes.
- [ ] 2.3 The spec's mutations fail `verify`. Verify: one run per mutation, saved in sparkforge-probes.
- [ ] 2.4 Three runs of the committed tree at each length, saved with `save-run.sh`. Verify: matching source hashes.

## 3. Records

- [ ] 3.1 Update `knowledge/playbooks/prefill-gemm.md`, `knowledge/gb10.md` and `docs/kernels.md`. Verify:
  `cargo test --test knowledge`.
