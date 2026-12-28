# Tasks

## 1. Plan, codegen and host calls

- [x] 1.1 `HcPrefillPlan::one_pass` and `Plan::with_hc_one_pass`. Verify: `cargo test --test hc_prefill`.
- [x] 1.2 `hc_prefill_combine_down`, generated in place of the combine and the down kernel. Verify: `cargo test --test hc_prefill`.
- [x] 1.3 `HcPrefill::mixer` launches the plan's version. Verify: `cargo check --features cuda`.
- [x] 1.4 `--hc-one-pass` on `plan`, `emit`, `verify` and `generate`. Verify: without it, `emit` writes `main`'s bytes for Flash Next and Llama 3.1 8B.

## 2. Verify

- [x] 2.1 Check the one pass against f64 with its own rounding order, and time it.
- [x] 2.2 Hold the norm factors to 1e-5. Verify: 17 planted bugs fail on spark-5.

## 3. GB10

- [x] 3.1 `verify configs/qwen3.8-flash-next-nvfp4.json --bench --prefill-tokens 16384` passes on spark-5 with and without `--hc-one-pass`.

## 4. Documentation

- [x] 4.1 `README.md`, `docs/kernels.md`, `knowledge/playbooks/hyperconnection.md`. Verify: `cargo test --test knowledge`.
- [x] 4.2 `openspec validate add-hc-one-pass-option --strict`.
