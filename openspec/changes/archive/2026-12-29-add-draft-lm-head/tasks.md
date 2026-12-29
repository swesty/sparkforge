# Tasks

## 1. Decision experiments

- [x] 1.1 Time the existing dense NVFP4 GEMV at 248,320 x 2,560 for 1 to 8 rows on a GB10 and save a run whose `env.txt` says `gpu_shared: no` and `cpu_shared: no`
- [x] 1.2 Compare BF16, 8-bit and 4-bit heads on the drafter's recorded hidden rows (score error, top-16 kept, same draft), with the simple and the searched scales, and settle D2

## 2. Planner and kernels

- [x] 2.1 Add `Plan::with_draft_head` and `--draft-head` on `plan`, `emit` and `verify`; verify with `cargo test`: plans without it are unchanged, Flash Next's copy and widths, the budget, and each refusal
- [x] 2.2 Generate the kernels; verify with `cargo test`: the manifest adds exactly the copy's entries, other kernels' source is unchanged, and the decode program never binds the copy

## 3. Loader

- [x] 3.1 Quantize a BF16 matrix while loading and read it back; verify with `cargo test`: bytes equal the block quantizer's at several staging sizes, planned bytes equal allocated bytes, a flipped byte, an infinity and an all-zero matrix
- [x] 3.2 Add `load-weights --draft-head`; verify with `cargo check --features cuda`

## 4. GB10

- [x] 4.1 Run `verify --draft-head --bench` at one row and widths 2 to 8 on a GB10 and record the run; at most 1.6 ms at one row, or the measured reason in the playbook
- [x] 4.2 Run `load-weights --draft-head` on the real checkpoint on a GB10 and record the run

## 5. Documents

- [x] 5.1 Update `docs/kernels.md` and the two GEMV playbooks, and verify `cargo test --test knowledge` passes
