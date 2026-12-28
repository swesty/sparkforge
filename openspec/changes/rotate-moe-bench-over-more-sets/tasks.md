# Tasks

GB10 runs go in `~/experiments/sparkforge-sha804` on spark-5, with the `vllm_qwen38_next` lane up and idle.

- [x] 1.1 Rotate over at least 16 sets. Verify: `cargo test --test moe`.
- [ ] 1.2 GB10, before and after in one session. Verify: `save-run.sh` runs of `verify --bench` for Flash Next and
  Qwen3-30B-A3B with matching source hashes; every set routed and bitwise.
- [ ] 1.3 Record the times and what limits these kernels. Verify: `cargo test --test knowledge --test kernel_planning_skill`.
