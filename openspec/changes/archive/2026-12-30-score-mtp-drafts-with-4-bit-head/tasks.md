# Tasks

## 1. Engine

- [x] 1.1 Bind `gemv_lm_head_draft` for every MTP draft when the plan has the copy; verify with `cargo test --test mtp_program --test verify_program`: every draft and nothing else, and without the copy the launches of before
- [x] 1.2 Load the copy beside the full head and admit its bytes and workspace; verify with `cargo test --test verify_program`: the load grows by exactly the three buffers, the arena by the workspace
- [x] 1.3 Add `generate --mtp-draft-head on|off`, the fallback with its reason, and the report's field; verify with `cargo test --test speculation`

## 2. Verification

- [x] 2.1 Hold the MTP layer check's draft scores to the copy's product; verify with `cargo check --features cuda`
- [x] 2.2 Run the round-graph and speculative-run GPU tests with the copy on a GB10
- [x] 2.3 Run `verify --mtp 4 --draft-head --mtp-prompt` on the real checkpoint on a GB10

## 3. Measurement

- [x] 3.1 Run the 8 fleet prompts with the copy on and off, alternating, with `--token-by-token`, and compare the ids with plain decode's
- [x] 3.2 Record tok/s, tokens per round, acceptance and load time of both, from runs whose `env.txt` says `gpu_shared: no` and `cpu_shared: no`, and settle the default (D4). Result: 7 of the 16 runs read `cpu_shared: yes` from readings that ended before decode began; the owner approved citing them with that said

## 4. Documents

- [x] 4.1 Update README, `docs/performance.md`, `docs/kernels.md` and the GEMV playbooks; verify `cargo test --test knowledge`
