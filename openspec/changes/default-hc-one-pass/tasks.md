# Tasks

## 1. Accuracy

- [x] 1.1 Fix the questions, the pass rule and the sample size on SHA-1430 before the first scored run.
- [x] 1.2 Both versions answer all 1,819 questions on spark-5, and the rule passes (sparkforge-probes `SHA-1430-one-pass-accuracy/judge.txt`).

## 2. Default

- [x] 2.1 The plan uses the one pass where it fits, and `--hc-exact` asks for the exact kernels. Verify: `cargo test`.
- [x] 2.2 The default writes the bytes `--hc-one-pass` wrote, and `--hc-exact` the former default's, for Flash Next; Llama 3.1 8B is unchanged.

## 3. GB10

- [ ] 3.1 `verify configs/qwen3.8-flash-next-nvfp4.json --bench --prefill-tokens 16384` passes on spark-5 with and without `--hc-exact`.
- [ ] 3.2 `cargo test --release --features cuda --test prefill_chunk` passes on spark-5.

## 4. Documentation

- [x] 4.1 `README.md`, `docs/kernels.md`, `docs/performance.md` and `knowledge/playbooks/hyperconnection.md`. Verify: `cargo test --test knowledge`.
- [x] 4.2 `openspec validate default-hc-one-pass --strict`.
