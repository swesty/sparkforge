# Tasks

## 1. Plan

- [x] 1.1 Record `down`'s form, bytes, stages and launch grid in the grouped plan, with the streaming form as the
      fallback; verify with `cargo test --test moe_prefill` cases for Flash Next at 4K and 16K, Inkling 2 mini, and the
      40,960-byte target.
- [x] 1.2 Size the N group at a third of the L2 and at most 5 tiles for the stationary form, and half the L2 for the
      streaming one, after checking the rule against rounds 3 to 7; verify with cases at 2,048, 4,096, 8,192, 16,384, 32,768 and 32,769 tokens.
- [x] 1.3 Print the form in `sparkforge plan`; verify with the plan-output test.

## 2. Kernel

- [x] 2.1 Generate the stationary `down` and keep the streaming one behind the plan's choice; verify with source tests that
      token indices are read before the adds in both forms and that `cargo check --features cuda` passes.
- [x] 2.2 Launch both modes and the MoE layer with the plan's grid; verify with the launch-list and compiled-plan tests.
- [x] 2.3 Update the pinned digests in `tests/bf12_storage.rs` and `tests/verify_rows.rs`, and say why there; verify that
      the full `cargo test` passes and the Llama and Qwen3 30B digests are unchanged.

## 3. Check on a GB10

- [x] 3.1 On spark-5, run `sparkforge verify configs/qwen3.8-flash-next-nvfp4.json --bench --moe-routes <routes>` at 4,096
      and 16,384 tokens; verify that every row passes, ordered mode included, and save the runs in sparkforge-probes.
- [x] 3.2 Run the grouped-kernel GPU test; verify 0 B of local memory and two blocks per SM for Flash Next, and compile
      Inkling 2 mini's grouped kernels with no spill.
- [x] 3.3 Time `main` and the change in one session, with the 48-layer total; verify that `env.txt` says `gpu_shared: no`
      and `cpu_shared: no`, and put the table in design.md.

## 4. Record

- [x] 4.1 Update the prefill playbook (both open questions, including `gate_up`'s bounds and the failed bulk and prefetch
      variants), the Legion entry in the MoE playbook, and `docs/kernels.md`; verify with `cargo test --test knowledge`.
- [x] 4.2 Update `README.md` and `docs/performance.md` where a headline number changes; verify each number against its cited
      run.

## Workflow follow-up

- Archive with `openspec archive keep-down-activations-stationary`, then check the merged specs.
- After the merge, update the capstone report and its web page with the new numbers and the merge commit. They sit outside this
  repository and publish what `main` does, so they follow the merge.
