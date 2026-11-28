# Tasks

## 1. Host side

- [x] 1.1 Add `src/mx8.rs`: the E4M3 and UE8M0 decoders, random operands in checkpoint format (E4M3 bytes uniform over every non-NaN value, scales over 2^-6..2^1 with 0x00 and 0x01 at fixed positions), the BF16-max overflow case, and an f64 reference. Verify in `tests/mx8.rs`: every UE8M0 byte decodes to 2^(e − 127) (NaN at 0xff), and the reference matches a naive dequantize-then-dot on a small case.

## 2. Planner

- [x] 2.1 Add `plan_gemv_mx8` (8 warps, 1 row per warp, grid ceil(N/8), 2K bytes of shared memory) for MXFP8 linears with K a multiple of 32, with an `mxfp8` flag on `GemvPlan` that is skipped in JSON when false. Verify in `tests/plan.rs` and `tests/flash_next.rs`: Flash Next `gdn_in_proj` has grid 2060 and 5,120 B of shared memory; the golden BF16 plans are unchanged.
- [x] 2.2 Fuse `gdn_in_proj` and `qsa_in_proj` when every member has one format in every layer. Verify in `tests/flash_next.rs`: Flash Next plans `gdn_in_proj` N 16,480 x36 and `qsa_in_proj` N 13,952 x12 with the same decode bytes as before; with layer 0's `in_proj_qkv` BF16 the members stay separate (`gdn_in_proj_qkv` x35, `gdn_in_proj_qkv_bf16` x1).
- [x] 2.3 Update the hybrid plan note to name every generated GEMV. Verify: the `tests/flash_next.rs` note assertion is updated.

## 3. Codegen

- [x] 3.1 Add the `GEMV_MX8` template (design decisions 1 to 3) with arguments `W, S, x, y`, and emit it for every MXFP8 GEMV, in hybrid and dense plans. Verify in `tests/flash_next.rs` and `tests/plan.rs`: Flash Next generates `gemv_gdn_in_proj`, `gemv_gdn_out_proj`, `gemv_qsa_in_proj`, `gemv_qsa_o_proj`, `gemv_shared_gate_up` and `gemv_shared_down` beside the two NVFP4 GEMVs; a tied dense head that resolves to MXFP8 is generated with the MXFP8 template, not the BF16 one.
- [x] 3.2 Move the planned-only refusal tests to a hybrid config with no NVFP4 or MXFP8 linear. Verify: `require_generated` still refuses it before any CUDA call.
- [x] 3.3 Compile the generated `model.cu` for Flash Next with NVRTC for `sm_121a` on spark-5. Verify: `sparkforge verify` gets past `Engine::load`, and the PR records the MXFP8 GEMVs' register counts and that they use no local memory.

## 4. Verification on the GPU

- [x] 4.1 Add the MXFP8 GEMV checks to `verify::gemvs`: checkpoint-format random inputs with the edge scales, the f64 reference, and the BF16-max overflow row. Verify on spark-5 (`verify`, without `--bench`): every MXFP8 check for `configs/qwen3.8-flash-next-nvfp4.json` passes below 1/64, and the NVFP4 checks still pass.
- [x] 4.2 Add `--bench` timing that rotates at least 8 copies and at least 3 x L2, with GB/s counting weight and scale bytes. Verify: `tests/mx8.rs` covers the copy count.
- [x] 4.3 Run `cargo run --release --features cuda -- verify configs/qwen3.8-flash-next-nvfp4.json --bench` and `verify configs/llama-3.1-8b.json --bench` (a BF16 regression check) on spark-5. Verify: record in the PR the host, CUDA version, worst errors, and each MXFP8 GEMV's µs and GB/s against the 225 GB/s bar (gated for GEMVs of 10 MB or more: `gdn_in_proj`, `qsa_in_proj`, `gdn_out_proj`, `qsa_o_proj`). The spark-5 serving lane stays up, because `verify` allocates well under 2 GB.

## 5. Docs and checks

- [x] 5.1 Update `README.md` where it lists generated kernels and planned MXFP8 work. Verify: `grep -n -i mxfp8 README.md` shows no claim that MXFP8 decode GEMVs are unimplemented.
- [x] 5.2 Run `tools/code-factory/verify.sh` on macOS, and `cargo test --release` plus `cargo check --features cuda` on spark-5. Verify: all pass, with counts recorded in the PR.

## 6. codex-review cycle 1 (#31)

- [x] 6.1 `fp:b686b7d5b3cf`: never fuse away a member's kernel (superseded by 7.1, which covers it). Verify: `tests/flash_next.rs` with all four GDN input projections NVFP4 keeps `gemv_gdn_in_proj_qkv` and `gemv_gdn_in_proj_z` generated (the test failed before the fix).
- [x] 6.2 `fp:f67e8b1dae7c`: an MXFP8 GEMV with no MXFP8 plan stays `planned` instead of reaching the BF16 GEMV by name. Verify: `tests/plan.rs` with a tied MXFP8 head at K = 4104 (failed before the fix).
- [x] 6.3 `fp:5e3cffb47e9c`: apply a scale of 1 or more to the chunk's partial sum. Verify on spark-5: the probe weight 4 x scale 2^127 x activation 2^-126 returns 8 on every MXFP8 GEMV, and `--bench` is unchanged.
- [x] 6.4 `fp:ca2ba175444a`: cover both edge scales and both probes at N = 1, K = 32. Verify: `tests/mx8.rs`.

## 7. codex-review cycle 2 (#31)

- [x] 7.1 `fp:021d94e1bdc4`: fuse only formats without per-tensor scales (BF16, MXFP8). Verify: `tests/flash_next.rs` with all four sparse-attention projections NVFP4 keeps them separate with their own NVFP4 GEMVs (failed before the fix); the all-NVFP4 GDN test still keeps `gemv_gdn_in_proj_qkv` and `gemv_gdn_in_proj_z`.
- [x] 7.2 `fp:e26276343fcd`: carry a chunk whose scaled sum reaches 2^100 or is not finite in f64, and reduce the warp in f64 when any lane did. Verify on spark-5: the cancelling probe returns 0 on every MXFP8 GEMV.
- [x] 7.3 `fp:b587cfc62c60`: probe each edge scale alone. Verify on spark-5: the probes found scale byte 0x00 flushed to zero under `--use_fast_math`; after splitting each scale (design decision 3) every MXFP8 GEMV returns 1.9921875 and 3.984375 exactly, and `tests/mx8.rs` checks the split for every byte.

## 8. codex-review cycle 3 (#31)

- [x] 8.1 `fp:b6ef4b7f8c94`: carry every chunk whose sum factor is below 1 in f64, so subnormal chunk sums survive flush-to-zero. Verify on spark-5: the probe weights 1 at K 0 and 16 with scale 0x00 returns exactly 2^-126 on every MXFP8 GEMV.
- [x] 8.2 `fp:c611b209657c`: redo a chunk in f64 from its operands when its f32 sum is not finite. Verify on spark-5: the probe 2, 2, -2, -2 x 2^126 in one chunk returns exactly 0.
- [x] 8.3 `fp:2948d8baafad`: time with scale bytes 121..128 repeating (`mx8::bench_scales`). Verify: `tests/mx8.rs` checks every 16-byte warp step holds both sides of 1; spark-5 numbers re-measured (`gdn_in_proj` 246-248 GB/s, against 262 with zero scales).
- [x] 8.4 Rebase on main after the runtime hardening merged (#30): read the stream through `Engine::stream()`. Verify: `cargo check --features cuda` and CI `verify`.

## 9. codex-review cycle 4 (#31, on the rebased head before the cycle-3 fixes)

- [x] 9.1 `fp:9c655c149cad`: a chunk overflowing before it cancels; the same case as 8.2, fixed by redoing the chunk in f64. Verify: the cycle-3 probe returns exactly 0.
- [x] 9.2 `fp:154cbce98aae`: keep subnormals in the kernel's f32 arithmetic (inline PTX without `.ftz`) and in its f32-to-f64 conversions. Verify on spark-5: probes weight 0.5 x 2^-126 at scale 2^127 (exactly 1) and 32 x 1/16 at scale 0x00 (exactly 2^-126) pass on every MXFP8 GEMV; `cuobjdump -sass` of `gemv_gdn_in_proj` shows no `.FTZ` instruction; bandwidth unchanged.
- [x] 9.3 `fp:5ed84809c4b8`: document that W and x are 16-byte aligned (kernel comment, kernel-codegen requirement, design decision 6). No host launcher for MXFP8 GEMVs accepts subviews yet.

## 10. codex-review cycle 5 (#31, on `406f002`, before the cycle-4 fixes)

- [x] 10.1 `fp:438b505ea55f`: apply the 2^100 limit to every f32 chunk add, so one lane's chunks cannot overflow its f32 sum. Verify on spark-5: the probe +2, -2, +2, -2 x 2^126 at K 0, 16, 512 and 528 returns exactly 0 on every MXFP8 GEMV.
- [x] 10.2 `fp:e3b7ffc3ac15`: covered by keeping subnormals (9.2). Verify on spark-5: the probe weight 2^-9 x 2^-126 x 2^127 returns exactly 2^-8.
- [x] 10.3 `fp:e2ea265d712e`: probes carry row 0 only and are written over row 0 on the GPU. Verify: `tests/mx8.rs` checks each probe is O(K).

## 11. codex-review cycle 6 (#31, on `056d0a3`, before the cycle-5 fixes)

- [x] 11.1 `fp:cc72d14ff5fb` and `fp:5ad1a2b220af`: the cycle-5 findings again (two chunks per lane; probes cloning the matrix), fixed in 10.1 and 10.3.
- [x] 11.2 `fp:3fa8590ef624`: every chunk that leaves the f32 path is redone in f64 from its decoded operands, so the scale cannot magnify the f32 rounding of its partial. Verify on spark-5: the probe +1, +1, -1 against 1, 2^-25, 1 at scale 2^127 returns exactly 2^102 on every MXFP8 GEMV; bandwidth unchanged (`shared_down` 183-184 GB/s after merging the two cold paths).

## 12. codex-review cycle 7 (#31, on `148f0bf`)

- [x] 12.1 `fp:2dac087dead1`: cap MXFP8 timing at 1,024 copies, and mark a GEMV whose copies do not reach 3 x L2 as launch-bound. Verify: `tests/mx8.rs` (N = 1, K = 32 gets 1,024 copies and is not a DRAM figure).
- [x] 12.2 `fp:b87dd429174d` and `fp:64cf2f94368b`: not fixed; cancellation below f32 rounding is outside the accuracy contract (design decision 8, kernel-codegen "MXFP8 GEMV accuracy is that of f32 accumulation").
