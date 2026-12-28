# Tasks

GB10 runs go in `~/experiments/sparkforge-sha757` on spark-5, with the `vllm_qwen38_next` lane up and idle.

## 1. Host side

- [x] 1.1 Prototype the attention and the selection and choose their designs. Verify: probes:SHA-757-qsa-prefill/README.md.
- [x] 1.2 Plan the stage and generate the kernels; other configs' plans and source stay byte-identical. Verify:
  `tests/qsa_prefill.rs` and the digest tests in `tests/verify_rows.rs` and `tests/bf12_storage.rs`.
- [x] 1.3 Checked host calls. Verify: the refusal test in `tests/qsa_prefill.rs`.
- [x] 1.4 Count the stage's buffers in the chunk plan and drop the missing-kernel entry. Verify: `tests/flash_next.rs`.

## 2. GB10

- [x] 2.1 `verify` checks and timings. Verify: `verify --bench --prefill-tokens 16384` passes, saved with `save-run.sh`, with
  matching source hashes.
- [x] 2.2 Broken kernels fail `verify`. Verify: probes:SHA-757-qsa-prefill/mutants.txt.

## 3. Records

- [x] 3.1 `knowledge/playbooks/qsa-attention.md` and `docs/kernels.md`. Verify:
  `cargo test --test knowledge --test kernel_planning_skill`.
