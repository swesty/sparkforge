# Tasks

GB10 runs go in `~/experiments/sparkforge-sha759` on spark-5, synced with
`~/Developer/experiments/sparkforge-probes/tools/spark-sync.sh SHA-759`. They run with the `vllm_qwen38_next` lane up and
idle; ask before stopping it. Hand-written probes and data go in sparkforge-probes `SHA-759-moe-prefill-routes/` first.

## 1. Toolchain and route data

- [x] 1.1 Compile one block-scaled `mma.sync kind::mxf4nvf4 m16n8k64` through `runtime`'s NVRTC options on spark-5.
  Verify: a `--features cuda` test that compiles and launches it passes on spark-5. If NVRTC refuses with `sm_121a`,
  change the option so it targets the `compute_121a` virtual architecture, add the gpu-runtime delta, and verify the
  existing kernels still compile.
- [x] 1.2 Write `export_routes.py` in sparkforge-probes. It converts lab `data/moe-routes` (`fd48d80`) into per-layer
  `routes/l<LL>.bin` (u32 tokens, u32 k, i32 ids, f32 weights), stored in LFS, with a README section. Verify: the
  script re-reads the files and reproduces `results.txt`'s experts-touched and busiest-expert medians, and the commit
  is pushed to Gitea.

## 2. Grouped prefill plan

- [x] 2.1 Add the grouped W4A4 plan to `src/plan.rs`:
  - eligibility, BN = BK = 128 and 8 warps;
  - the BM rule, the stage search with shared-memory bytes, the grid bound, and the down kernel's N-group size G;
  - the notes for weight-only experts, a width that does not tile, and a target too small.

  Verify: one `cargo test` per kernel-planning scenario (Flash Next, weight-only, width 704, BM at 16,384 and 4,096,
  the 49,152-byte target, 1,792 M-tiles, G = 1 and G = 5) passes.
- [x] 2.2 Show the grouped plan in `sparkforge plan` output. Verify: the output for
  `configs/qwen3.8-flash-next-nvfp4.json` names both grouped kernels with BM, stages, shared-memory bytes and G, and
  any test of the plan output is updated.

## 3. Scale count at load

- [x] 3.1 Count zero and subnormal routed-expert scale bytes per layer in `src/repack.rs` and `src/load_plan.rs`, and
  keep the count with the layer's buffers. Verify:
  - a tiny-checkpoint test with one 0x03 `down` byte gives count 1, and the decode GEMV's reference still reads
    3 × 2^-9;
  - a test with only normal bytes gives 0;
  - `load-weights` (the hybrid loader; `verify-weights` loads dense checkpoints) on spark-5 prints 0 for every Flash
    Next layer.

## 4. Host numerics and route table

- [x] 4.1 Add `fp4::quantize_rows` (design.md D9) and the K-order byte permutation. Verify: `cargo test` passes for a
  zero block, a saturating block, round-to-nearest-even ties for both E4M3 and E2M1, and the permutation round trip.
- [x] 4.2 Add the route table builder in `src/moe_prefill.rs` (design.md D6). Verify: `cargo test` covers the
  4,096-token build (40,960 rows, contiguous experts in token order, slot back-pointers, M-tiles of at most BM), an
  expert with 37 rows, and the bad-id error naming the token, slot and id.
- [x] 4.3 Add the staged f64 references: `gate_up` from quantized rows to the f64 SiLU(gate) × up; `down` from given
  intermediate bytes to the weighted per-token sum. Verify: `cargo test` on a 2-expert, 64-wide model against values
  worked by hand.

## 5. Kernels and host launch

- [x] 5.1 Generate `quant_fp4_rows` from the plan and list it in the manifest. Verify: a `cargo test` checks the
  manifest status and the `constexpr` shapes in the source, and `cargo check --features cuda` passes.
- [x] 5.2 Generate `gemm_moe_gate_up_fp4` (design.md D2, D4, D10). Verify: a `cargo test` checks the manifest entry
  and the source's shapes, `cargo check --features cuda` passes, and the kernel compiles on spark-5 with no spills
  (`-Xptxas -v` or NVRTC log).
- [x] 5.3 Generate `gemm_moe_down_fp4` in atomic mode (N-group order, f32 reduction; BF16 since 7.3) and ordered mode, plus
  `moe_prefill_combine`. Verify: as in 5.2, for all three entries.
- [x] 5.4 Add the checked host launch in `src/moe_prefill.rs`, bound to the layer's decode buffers. Verify: `cargo
  test` covers each refusal (T over the plan, a short or misaligned buffer, a table built for another T, k or BM, a
  nonzero scale count) on the host-side check, with no launch.

## 6. Verification rows

- [x] 6.1 Add `verify --moe-routes <dir>`: the route file reader, the 4K and 16K chunks, and skip rows without the
  flag. Verify: `cargo test` covers a short file, an out-of-range id (naming the file and token), the 16K chunk's
  1,816 repeated tokens, and the skip message naming the flag.
- [x] 6.2 Add the grouped inputs and the per-stage checks. The inputs have a `down` `input_scale` spread of at least
  743× and every normal E4M3 exponent. Verify: `verify --moe-routes` for Flash Next on spark-5 passes every stage on
  both chunks. Record the worst errors.
- [x] 6.3 Add the combine-mode checks: atomic and ordered over the same preset accumulator, and the ordered repeat over
  a NaN sentinel. Verify: both pass on spark-5, and the ordered accumulators are bitwise identical.
- [x] 6.4 Run each mutation from the specs on spark-5, then revert it:
  - expert 0's `down` scale used for every expert;
  - a dropped ragged row;
  - the routing weight applied twice;
  - a combine that skips the last slot.

  Verify: each makes a named row fail. Record the four failing rows for the PR.

## 7. Bench and decision experiments

- [x] 7.1 Add the grouped bench rows: per-layer ms, the weight floor from touched-expert bytes and the target's
  measured bandwidth, and `gate_up` and `down` TFLOP/s from routed rows. Launches rotate over expert-table copies when
  the touched bytes are under 3 × L2. Verify: `cargo test` covers the floor and FLOP arithmetic and the copy count,
  and `verify --bench --moe-routes` prints the rows on spark-5.
- [ ] 7.2 Decision experiment for BM (design.md D7): time BM = 64 and 128 on both chunks. If they disagree with the
  256-row threshold, move it and update the kernel-planning delta and its tests. Verify: the four timings and the
  decision are written in `knowledge/playbooks/prefill-gemm.md`, citing the saved run.
- [ ] 7.3 Decision experiment for the combine (design.md D5): time atomics in expert order, atomics in N-group order
  with f32, and N-group order with BF16 (G = 2), on the 16K chunk, as a probe in sparkforge-probes built from the
  generated source. Keep f32 in N-group order unless BF16 is faster and passes 6.2's tolerance; otherwise update the
  deltas. Verify: the timings and the decision are in the playbook, and the probe is pushed.
- [ ] 7.4 Run `tools/save-run.sh SHA-759 grouped-prefill -- verify configs/qwen3.8-flash-next-nvfp4.json --bench
  --moe-routes <dir>` on spark-5 (`sparkforge verify --bench` on a GB10 for every new kernel). Verify: every grouped
  row passes, and the run directory holds per-layer ms against the floor and against b12x's 36.8 ms, and the TFLOPS
  for each kernel. The PR records the host, CUDA version and those numbers.
- [ ] 7.5 Update `knowledge/playbooks/prefill-gemm.md` ("Current best", "Tried") and `docs/kernels.md` with the
  measured numbers, and close the playbook's combine and BM open questions. Verify: `cargo test --test knowledge
  --test kernel_planning_skill` passes.

## 8. Integration

- [ ] 8.1 Run `openspec validate add-nvfp4-prefill-gemm --strict`, `cargo test` and `cargo check --features cuda`.
  Verify: all pass, then `wt ready` opens the PR with "Part of SHA-759".

## Workflow follow-up

- After the merge, `openspec archive add-nvfp4-prefill-gemm` in its own PR, as SHA-916 did.
- Reap `~/experiments/sparkforge-sha759` with `tools/spark-reap.sh SHA-759 --pr <n>`, and add the headline numbers to
  `runs/progression.md`.
- SHA-777 builds the route table on the device and wires the kernels into a 16K prefill.
