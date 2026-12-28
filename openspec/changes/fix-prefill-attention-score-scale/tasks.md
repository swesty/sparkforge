# Tasks

GB10 runs go in `~/experiments/sparkforge-sha1407` on spark-5, with the `vllm_qwen38_next` lane up and idle.

## 1. Host side

- [ ] 1.1 Scale the FP32 scores in `qsa_prefill_attention`. Verify: task 2.1.
- [ ] 1.2 Refuse a chunk longer than the model's positions. Verify: `tests/qsa_prefill.rs`.
- [ ] 1.3 Check that a block's list is well formed. Verify: `tests/qsa_prefill.rs`.
- [ ] 1.4 Accept the key codes that a rounding tie gives. Verify: the three recorded codes in `tests/qsa.rs`.

## 2. GB10

- [ ] 2.1 The equal-score row, and the outputs filled before the NaN run. Verify: `verify --prefill-tokens 16384` passes the
  QSA prefill rows on seeds 7, 1234, 24301 and 20 others.
- [ ] 2.2 Planted bugs fail `verify`: a scaled query, a second pass that skips unchanged outputs, a group listed twice, a key
  code two steps off. Verify: probes, `SHA-1407-qsa-prefill-checks/`.
- [ ] 2.3 Time the attention at 16,384 tokens against `main` in the same session. Verify: `save-run.sh` runs with matching
  source hashes.

## 3. Records

- [ ] 3.1 `knowledge/playbooks/qsa-attention.md` and `docs/kernels.md`. Verify:
  `cargo test --test knowledge --test kernel_planning_skill`.
