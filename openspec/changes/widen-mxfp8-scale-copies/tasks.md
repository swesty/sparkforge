# Tasks

## 1. Kernel

- [x] 1.1 Plan `scale_bytes` and the shared memory it needs; host tests for both K classes.
- [x] 1.2 Load, index and refill the scales by `scale_bytes` in the generated GEMM.
- [x] 1.3 Require the scales' alignment in the host call, and check both sides' refusals in `verify`.

## 2. Measure on spark-5

- [ ] 2.1 `verify` passes at 1,024, 4,096 and 16,384 tokens, and a wrong scale word or copy fails it.
- [x] 2.2 Time main and the change in six randomly ordered pairs at 4,096 and 16,384 tokens.
- [ ] 2.3 `verify --bench` at the final commit, saved in sparkforge-probes.

## 3. Record

- [ ] 3.1 The prefill playbook: current best, what each cost is worth, and the open question on the rest of the peak.
