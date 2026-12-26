# Tasks

## 1. Down kernel's adds

- [x] 1.1 Read the rows' token indices before the add loop and add with `mp_red_bf16x2`; host test on the source.
- [x] 1.2 Check the compiled kernel on spark-5: `RED`, no `ATOM`.

## 2. Two blocks per SM

- [x] 2.1 `smem_for_blocks_per_sm` and the grouped plan's limit; host tests for both chunk sizes and the smaller target.
- [x] 2.2 `gate_up`'s epilogue with one f32 per element, and `__launch_bounds__(256, 2)` on the three GEMM entries.
- [x] 2.3 GPU test: 0 B of local memory and two blocks per SM at both block heights, from the driver's own compile.
- [x] 2.4 Compile Inkling 2 mini's grouped kernels for `sm_121a` with no spill.

## 3. Choose the block shape by measurement

- [x] 3.1 Time main, step 1 alone, BM = 64 with two blocks, BM = 64 with one, and BM = 128 with two at 4K, 8K, 16K and
      32K on spark-5, at least 3 undisturbed runs each, and record the table in design.md.
- [x] 3.2 `sparkforge verify configs/qwen3.8-flash-next-nvfp4.json --bench --moe-routes <routes>` passes at the final
      commit, with the 48-layer total beside main's.

## 4. Record

- [x] 4.1 `docs/kernels.md` and the prefill playbook: current best, what was tried, what was looked up.
