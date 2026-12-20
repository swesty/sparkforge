# Tasks

## 1. Layout

- [x] 1.1 Add the by-thread row layout to `src/bf12.rs` (packer, unpacker, width check, whole-matrix `pack` / `unpack`) and verify with `cargo test`: round trip of every bit pattern and of the special values by thread at K = 32, 1,024 and 10,240; thread t's bytes at 32 t and K + 16 t; equal row and escape tables in both layouts; rows packed by thread fail to unpack by lane; the by-lane tests unchanged

## 2. Planner

- [x] 2.1 Make `hc_down_inject` and `hc_down_final` eligible under `--bf16-storage bf12` and budget them at their packed bytes; verify with `cargo test`: the default plan and source still match the pinned digests, Flash Next packs the three linears with a note listing them, the down kernels read 482.9 MB per token and keep their grid and threads, `hc_up` is unchanged, and a mixer with a stream count other than 4 fails planning by name

## 3. Loader

- [x] 3.1 Carry the layout in the 12-bit pieces and in the engine's bindings, and assemble a mixer's down and injection matrices by thread; verify with `cargo test` on a tiny hybrid checkpoint with a 512-wide residual: six buffers per mixer sized from headers, one read of each matrix, the read-back unpacks to the stored tensors, a flipped byte in any buffer fails it, and `lm_head` still loads by lane

## 4. Kernel

- [x] 4.1 Add the 12-bit down template and generate it for packed down linears with the BF16 plan's launch shape; verify with `cargo test`: the manifest's arguments, no BF16 down kernel in the source, the packed loads and the base load before `pdl_entry()`, the kernel in `Generated::pdl`, `gemv_hc_up` unchanged
- [x] 4.2 Bind the six packed buffers in the mixer stages (null injection for the final mixer); verify with the binding tests: every mixer stage binds them, the arena is unchanged, a manifest and a plan that disagree do not bind
- [x] 4.3 Extend `verify`'s HyperConnection down check for packed weights (reference and replay cases, bitwise against the BF16 kernel in a second engine, wrong base and wrong escape controls, both kernels timed, PDL-chained and `hc_mixer` rows on packed copies) and `bf12::plant_escapes` for per-stream corners; verify with `cargo test` for the planting and `cargo check --features cuda`
- [ ] 4.4 Run `sparkforge verify configs/qwen3.8-flash-next-nvfp4.json --bench --bf16-storage bf12` on a GB10 with the lane idle and save it with `tools/save-run.sh`: host, CUDA version, the down kernels' rows (bitwise, plain and PDL-chained times against the BF16 kernel), the register count from `kernel_regs.py`

## 5. Step measurement

- [ ] 5.1 Run `generate` on Flash Next with `--bf16-storage bf12` on main and on this branch on a GB10 and verify the greedy token ids are equal (the lane stops: ask first)
- [ ] 5.2 Run the paired 4K decode step series, main against this branch, both with `--bf16-storage bf12` (six randomized pairs, `paired.py`), and record the verdict, gain or not, and the load line in the PR and `runs/progression.md`
- [ ] 5.3 Document the wider eligibility in the README and `docs/performance.md`, add the experiment, the kernel rows and the step result to `knowledge/playbooks/hyperconnection.md` (Last checked forward), and verify `cargo test --test knowledge` passes

## Workflow follow-up

- Archive the change with `openspec archive add-bf12-hc-down` after the PR merges.
- Reap `~/experiments/sparkforge-sha916-base` and `-hcskip` on spark-5 once the series is done.
