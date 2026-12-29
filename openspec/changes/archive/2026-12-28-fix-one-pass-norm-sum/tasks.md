# Tasks

## 1. Kernel

- [x] 1.1 Add each step's squares before the running sum, and form pointers only for data that exists. Verify: `cargo test --test hc_prefill`.
- [x] 1.2 Without `--hc-one-pass`, `emit` writes `main`'s bytes for Flash Next and Llama 3.1 8B.

## 2. Verify

- [x] 2.1 Run the reviewer's state in buffers of exactly the chunk's size. Verify: `cargo check --features cuda`.
- [x] 2.2 The new rows fail on the old one-pass kernel on spark-5, and pass on the new one and on the default kernels.

## 3. GB10

- [x] 3.1 `verify configs/qwen3.8-flash-next-nvfp4.json --bench --prefill-tokens 16384 --hc-one-pass` passes on spark-5, timed against the old kernel in alternating pairs.

## 4. Documentation

- [x] 4.1 `knowledge/playbooks/hyperconnection.md`. Verify: `cargo test --test knowledge`.
- [x] 4.2 `openspec validate fix-one-pass-norm-sum --strict`.
