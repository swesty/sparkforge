# Tasks

## 1. Codegen

- [x] 1.1 Split `HC_DOWN_ROWS` into `HC_DOWN_PRE` and `HC_DOWN_ROWS`, for both storages. Add the argument lists, and push `hc_down_pre_m<M>` once per width. Verify: `cargo test`.
- [x] 1.2 Tests: the new arguments, one pre-pass per width, none without widths, and no step input `__restrict__` or read before the wait, for widths 2 to 8 in both storages. Verify: `cargo test --test verify_rows`.

## 2. Verify

- [x] 2.1 Check the pair against M = 1, plain and PDL-chained, and time both launches as one row. Verify: `cargo check --features cuda`.
- [x] 2.2 On spark-5, planted bugs in each kernel fail the check and name the tokens.

## 3. GB10

- [x] 3.1 `verify configs/qwen3.8-flash-next-nvfp4.json --bench --verify-rows 2,3,4,5,6,7,8` under both storages: every width down row passes, and the slope per token is below 7.6 µs.
- [x] 3.2 No load of either kernel sits between `PREEXIT` and `ACQBULK` in the compiled code, built as the engine builds it.

## 4. Documentation

- [x] 4.1 Update `knowledge/playbooks/hyperconnection.md` and `gemv-m2-5.md`, and `docs/kernels.md`. Verify: `cargo test --test knowledge`.
- [x] 4.2 `openspec validate split-hc-down-width --strict`.
