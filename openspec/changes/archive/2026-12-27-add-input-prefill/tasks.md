# Tasks

GB10 runs go in `~/experiments/sparkforge-sha1364` on spark-5, with the `vllm_qwen38_next` lane up and idle.

## 1. Host side

- [x] 1.1 Prototype three splits of the PLE apply step at 16,384 tokens and keep the fastest. Verify:
  probes:SHA-1364-ple-prefill/run-1.txt.
- [x] 1.2 Plan the stages and generate the six kernels; other configs' plans and source stay byte-identical. Verify:
  `tests/input_prefill.rs` and the digest tests in `tests/verify_rows.rs` and `tests/bf12_storage.rs`.
- [x] 1.3 Checked host calls. Verify: the refusal tests in `tests/input_prefill.rs`.
- [x] 1.4 Count the stage's scratch in the chunk plan and drop the two missing-kernel entries. Verify:
  `tests/flash_next.rs`.

## 2. GB10

- [x] 2.1 `verify` checks and timings. Verify: `verify --bench --prefill-tokens 16384` passes in three runs of one
  clean commit, saved with `save-run.sh`, with matching source hashes.
- [x] 2.2 Broken kernels fail `verify`. Verify: nine mutations, probes:SHA-1364-ple-prefill/mutants.txt.
- [x] 2.3 Explain the largest errors. Verify: probes:SHA-1364-ple-prefill/gate_ties.txt.

## 3. Records

- [x] 3.1 `knowledge/playbooks/ple.md`, its rows in the planning skill and `knowledge/README.md`, and `docs/kernels.md`.
  Verify: `cargo test --test knowledge --test kernel_planning_skill`.
