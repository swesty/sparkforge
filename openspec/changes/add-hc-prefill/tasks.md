# Tasks

GB10 runs go in `~/experiments/sparkforge-sha1360` on spark-5, with the `vllm_qwen38_next` lane up and idle.

## 1. Host side

- [x] 1.1 Prototype the mixer over 16,384 tokens and choose a design. Verify: probes:SHA-1360-hc-prefill/chain-1.txt.
- [x] 1.2 Plan the mixers and generate the kernels; other configs' plans and source stay byte-identical. Verify:
  `tests/hc_prefill.rs` and the digest tests in `tests/verify_rows.rs` and `tests/bf12_storage.rs`.
- [x] 1.3 Checked host calls. Verify: the refusal tests in `tests/hc_prefill.rs`.
- [x] 1.4 Count the mixer's scratch in the chunk plan and drop the missing-kernel entry. Verify: `tests/flash_next.rs`.

## 2. GB10

- [ ] 2.1 `verify` checks and timings. Verify: `verify --bench --prefill-tokens 16384` passes with BF16 and with 12-bit
  down weights, saved with `save-run.sh`, with matching source hashes.
- [x] 2.2 Broken kernels fail `verify`. Verify: probes:SHA-1360-hc-prefill/mutants.txt.

## 3. Records

- [ ] 3.1 `knowledge/playbooks/hyperconnection.md`, the planning skill's table and `docs/kernels.md`. Verify:
  `cargo test --test knowledge --test kernel_planning_skill`.
