# Tasks

GB10 runs go in `~/experiments/sparkforge-sha777` on spark-5, synced with
`~/Developer/experiments/sparkforge-probes/tools/spark-sync.sh SHA-777`. They run with the `vllm_qwen38_next` lane up
and idle, except task 7.2, which needs the lane stopped. Ask before stopping it. Hand-written probes and data go in
sparkforge-probes `SHA-777-moe-prefill-layer/` first.

## 1. Checkpoint facts

- [x] 1.1 Write `shared_scales.py` in sparkforge-probes `SHA-777-moe-prefill-layer/`. On the CPU, it reads every
  shared-expert `weight_scale` byte (gate, up, down) of the 48 layers of snapshot `6909a5bed089` and every
  `mlp.gate.weight` and `mlp.shared_expert_gate.weight` dtype and shape, then prints the scale-byte histogram's minimum
  and maximum per matrix. Verify: the script runs on spark-5 without the GPU, its output shows every byte in 10..=246
  (or the change stops here and goes back to design D4), and the commit is pushed to Gitea.

## 2. Plan

- [x] 2.1 Add `plan_moe_prefill_layer` to `src/plan.rs`:
  - three BF16 tiles from `plan_gemm` at M = T;
  - the route block of 32 tokens and the block count;
  - every scratch size;
  - the note for a router, gate or shared expert in another format.

  Verify: one `cargo test` per kernel-planning scenario passes (Flash Next at 16K tiles and scratch, router in MXFP8,
  512 blocks, no `gemm_shared_gate_up` generated).
- [x] 2.2 Show the MoE-layer prefill plan in `sparkforge plan` output. Verify: the output for
  `configs/qwen3.8-flash-next-nvfp4.json --prefill-tokens 16384` names the three tiles and the scratch total, and the
  plan-output test is updated.

## 3. Kernels

- [x] 3.1 Give the `GEMM` template an output type, and generate `gemm_moe_router` (f32), `gemm_moe_shared_gate_up` and
  `gemm_moe_shared_down` (BF16) from the layer plan. Verify:
  - a `cargo test` shows the dense models' generated source and cache key unchanged;
  - a test shows Flash Next's manifest has the three entries with the plan's grid, block and shared memory.
- [x] 3.2 Generate `moe_prefill_topk` (D2). Verify: a `cargo test` checks the generated source compiles in the NVRTC
  test harness, and a `--features cuda` test on spark-5 gives the two kernel-codegen top-k scenarios (tie at the cutoff
  to the lower id, identical tokens) exactly.
- [x] 3.3 Generate `moe_route_count`, `moe_route_scan` and `moe_route_scatter` (D3). Verify: a `--features cuda` test
  on spark-5 builds tables from random routes of 1, 31, 32, 33, 4,096 and 16,384 tokens and from the ten-experts route,
  and each equals `RouteTable::build`. The 16,384-token build is repeated and is bitwise identical.
- [x] 3.4 Generate `mx8_to_bf16` (D4) and `moe_prefill_shared_combine` (D5), plus `silu_mul` at INTER = 640 if no
  generated `silu_mul` already has that width. Verify: a `--features cuda` test checks every finite E4M3 code under
  scale bytes 10, 127 and 246 bitwise against a host dequantization, and checks that a gate logit of -200 writes zero.

## 4. Host side

- [x] 4.1 Add `DeviceRoutes::build` (D3): the plan's shape, from the layer call's top-k buffers or from host-validated
  routes. Verify: `cargo test` covers the host refusals (id 512, an ids buffer of 163,839 for 16,384 tokens), and no
  other constructor of `DeviceRoutes` exists (`grep`).
- [x] 4.2 Add `SharedBf16::build` (D4): the scale-range check that names the layer, matrix, position and value, then
  the copy. Verify: `cargo test` checks the range edges 9, 10, 246 and 247 on host bytes, and a `--features cuda` test
  builds the 48-layer size of 471,859,200 bytes from synthetic buffers.
- [x] 4.3 Add `MoePrefillScratch` and `moe_prefill::layer` (D6), with every check in the spec before the first launch.
  Verify: `cargo test` covers 16,385 tokens on a 16,384 plan, a logits buffer one element short, and expert buffers of
  another layer shape, each failing before any launch with the names the spec gives.
- [x] 4.4 Update `docs/kernels.md` with the new kernels and the layer call's order. Verify: the kernels' names in the
  doc match the manifest (`cargo test --test knowledge` and any doc-name test pass).

## 5. Verification rows

- [x] 5.1 Add the router and top-k rows (D8) to `verify`. Verify: `cargo run --release --features cuda -- verify
  configs/qwen3.8-flash-next-nvfp4.json` on spark-5 passes both rows and prints the cutoff-tie count. A mutation that
  swaps a token's 9th and 10th ids fails the top-k row, naming the token (kept as a mutation script in
  sparkforge-probes).
- [x] 5.2 Extend `--moe-routes` to read every present `l<LL>.bin`, and add the bitwise route-table rows for each
  layer at 4K and 16K and for the router's own ids. Verify: `verify --moe-routes <probes>/SHA-759-moe-prefill-routes/routes`
  on spark-5 passes 97 table rows; with only `l47.bin` present it runs one layer and says so.
- [x] 5.3 Add the shared-copy row and the layer rows (ordered against the f64 reference, a repeat bitwise, atomic
  against ordered within k + 1 half-steps). Verify: they pass on spark-5, and a mutation that skips the shared write
  fails the layer row, naming the first token.

## 6. Bench

- [x] 6.1 Add the 48-layer bench (D9) to `verify --bench --moe-routes`: per-layer routed and route-table rows, router,
  top-k and shared timed once, the sums, and both bars with their labels. Verify: `cargo test` checks the sums and
  labels from fixed row times, including the one-layer case.
- [x] 6.2 Run `sparkforge verify --bench --moe-routes` on spark-5 for Flash Next, beside the idle lane, saved with
  `tools/save-run.sh SHA-777 moe-prefill-layer -- verify configs/qwen3.8-flash-next-nvfp4.json --bench --moe-routes
  <routes>`. This covers every new kernel. Verify: the run directory under sparkforge-probes `runs/` holds the 48
  per-layer rows, the sums ("MoE ms per 16K prefill" for routed, router, routing, shared and total) and both bars, and
  is pushed to Gitea.
- [x] 6.3 Write the measured numbers back:
  - `knowledge/playbooks/moe-grouped-gemv.md` gets this planning check's four published rows, the routed 48-layer sum
    and the stage split, and moves "Last checked" forward;
  - `knowledge/playbooks/prefill-gemm.md` gets the router and shared GEMM TFLOPS at M = 16,384.

  Verify: `cargo test --test knowledge` passes.

## 7. Real weights

- [x] 7.1 Add `load-weights --check-moe-prefill` (D10): layers 0 and 47, 64 unit-RMS tokens, the layer call against the
  decode MoE chain per token, staged (gate·up on NVFP4-rounded x against the stored intermediate within 3 steps; down on
  the stored rows, the ordered output below 1/64 and the atomic one within its bound of it; the plain W4A16 gap
  printed beside them), ids compared up to cutoff ties. Verify:
  `cargo test` covers the flag's parsing and its refusal without `--features cuda`, the host rounding against the
  stored rows the prefill reads, and the stage score of an exact, a one-code-flipped and a wrong row.
- [ ] 7.2 With the owner's go-ahead to stop the spark-5 lane, run `load-weights --ple disk --check-moe-prefill` on the
  reference checkpoint, saved with `save-run.sh`, then restore the lane. Verify: both layers pass both stages, the
  largest difference and the tie-token count are in the run directory, and `curl :8112/health` returns 200 after the
  restore.

## Workflow follow-up

- Open the PR with `wt ready` (Part of SHA-777), recording host, CUDA version, run directories and the numbers.
- After merge: `openspec archive add-moe-prefill-layer` in its own PR, the progression row in sparkforge-probes
  `runs/progression.md`, the completion note, and the reap of `~/experiments/sparkforge-sha777`.
