# Proposal: grouped NVFP4 W4A4 prefill GEMMs for routed experts

## Why

Flash Next's only NVFP4 matmuls are its 512 routed experts, and sparkforge has no prefill kernel for them: every NVFP4
`gemm_<linear>` is `planned` with no source, so a 16K prefill cannot run on GB10's block-scaled FP4 tensor cores
(498 TFLOPS measured, `mma.sync kind::mxf4nvf4 m16n8k64`). vLLM's b12x kernel takes 36.8 ms per layer for a 14.5K-token
prompt on this GB10 (4 × 9.2 ms per 4K chunk, gb10-kernel-lab REPORT §13.11, measured), about 7× the 5.3 ms per-layer
DRAM floor for the weights one 16K chunk touches (unverified arithmetic,
`knowledge/playbooks/prefill-gemm.md`). This change builds the kernels; SHA-777 wires them into a 16K-chunk prefill.

Two experiments on spark-5 settled the design inputs (probes:SHA-759-moe-prefill-routes, measured 2026-12-20):

- **Activation scales.** The checkpoint's gate/up `input_scale` is one value per layer, shared by all 512 experts. Each
  token can therefore be quantized once per layer, before routing, and match the checkpoint exactly. `down`'s
  `input_scale` differs per expert (up to 743× within a layer), so the `gate_up` epilogue requantizes with each
  expert's own scale.
- **Weight layout.** An `m16n8k64` kernel that reads the decode GEMV's packed expert layout gives output bitwise equal
  to the same kernel reading the checkpoint layout. So the experts keep one copy (about 68 GB) and the decode GEMV does
  not change.

## What Changes

- **Activation quantizer** `quant_fp4_rows`: BF16 hidden rows to NVFP4 (E2M1 codes plus a per-16 E4M3 scale) with the
  layer's gate/up `input_scale`. It writes the K order the packed weights need.
- **Grouped `gate_up` kernel** `gemm_moe_gate_up_fp4`: one launch covers every routed row of a chunk. It gathers
  quantized token rows by a sorted route table and reads the decode GEMV's packed weights. Its epilogue applies the
  global scales and SiLU·mul, then requantizes to NVFP4 with the expert's own `down` `input_scale`.
- **Grouped `down` kernel** `gemm_moe_down_fp4`: it multiplies each row by its routing weight and the global scales.
  It has two generated modes:
  - **atomic:** each row's output is added into a BF16 `[tokens, hidden]` accumulator, one `bf16x2` reduction per
    column pair. This is the production path, so the sum's rounding order varies from run to run. (The proposal
    planned f32; the task 7.3 experiment chose BF16, design.md D5.)
  - **ordered:** each routed row's output is stored, then `moe_prefill_combine` sums every token's rows in slot order.
    Repeats are bitwise identical. `verify` uses this mode, and SHA-773's golden check can too. It is never the
    production path.
- **A route table contract**, the interface SHA-777's device-side router front end will fill: sorted row → token,
  routing weight, and one entry per M-tile (expert, first row, row count). In this change the table is built on the
  host, from routes replayed out of a real prefill.
- **Planning:** NVFP4 routed experts with static activation scales get a grouped prefill plan: tile, stages, shared
  memory, grid bound and raster order, all derived from the config and `target.rs`.
- **Loading:** the loader counts routed-expert scale bytes that are not normal E4M3. A W4A4 prefill launch on a layer
  with any such byte fails and names the layer. Decode is unaffected.
- **Verification:** `verify` gains `--moe-routes <dir>` and checks each stage against an f64 reference on a 4K chunk
  and a 16K chunk of replayed routes. It checks the two combine modes against each other, and checks that ordered
  mode repeats bitwise. `--bench` reports per-layer ms, the layer's DRAM floor and separate TFLOPS for `gate_up` and
  `down`.

## Capabilities

### New Capabilities

None. Every behavior here extends an existing capability.

### Modified Capabilities

- `kernel-planning`: a grouped W4A4 prefill plan for NVFP4 routed experts (tile search, M-tile size, grid bound,
  raster order for the combine).
- `kernel-codegen`: the quantizer, the two grouped GEMMs with fused epilogues, the two combine modes, the route table
  contract and the scale conversion from the packed layout.
- `weight-loading`: a per-layer count of routed-expert scale bytes that are not normal E4M3.
- `gpu-verification`: replayed-route checks per stage, the combine-mode checks, and the prefill MoE bench.

## Expected effect on GB10

Routed-expert time per layer for one 16K chunk:

- **Bar:** vLLM b12x, 36.8 ms per layer for these tokens (measured, lab REPORT §13.11).
- **Floor:** 5.3 ms of weight reads per layer, plus 2.6–5.1 ms for the combine's traffic, so 7.9–10.4 ms in all
  (unverified arithmetic, design.md D5). The combine's cost depends on its raster order and accumulator type, which D5
  makes a decision experiment.
- **Compute:** 2.9 ms at peak, 3.2–3.6 ms with M-tile padding, 6.0 ms at 60% of peak. This can overlap the memory
  traffic.
- **Expectation:** under 12 ms per layer, at least 3× faster than b12x (unverified until measured).

How it will be measured: `verify --bench` on spark-5 with `--moe-routes`, saved with `tools/save-run.sh`. It reports:

- per-layer ms against the floor;
- TFLOPS for `gate_up` and for `down`, each against the 498 TFLOPS peak.

The PR records the host, CUDA version, the run directory, and a same-session b12x comparison if the lane allows it.
TTFT is not measured here; SHA-777 owns it.

## Non-goals

- Routing on the device: SHA-777 owns the router front end (top-k over a chunk, sort by expert, the M-tile table),
  16K chunking, `prefill_chunk` wiring and TTFT.
- The shared expert (MXFP8), attention, GDN and the dense layers at prefill (SHA-776 and others).
- W4A16 prefill for small expert groups (FreeToken's fallback below 4 rows per expert). Every M-tile runs W4A4 here.
- Routed-expert scales that are not normal E4M3 (zero or subnormal) at prefill. This checkpoint has none (7.55e9
  bytes checked); such a layer is refused, not computed slowly.
- Changing the decode GEMV or the expert weight layout (SHA-916 owns decode).
- The prefill estimate's MoE terms (`gpu-verification`, "The MoE prefill estimate counts only the experts a prompt can
  reach"), which SHA-777 updates when prefill is wired.

## Impact

- **Code:**
  - `src/plan.rs`: the grouped plan.
  - `src/codegen.rs`: the kernels, generated as CUDA with `constexpr` shapes.
  - A new `src/moe_prefill.rs`: the host launch, its checks, and the route table builder.
  - `src/fp4.rs`: the host quantizer and the reference.
  - `src/load_plan.rs` and `src/repack.rs`: the scale count.
  - `src/verify.rs`: the checks and the bench.
- **CLI:** `verify --moe-routes <dir>`. Without the flag, the replayed-route rows report an honest skip that names the
  flag.
- **Data:** one route file per layer, exported from gb10-kernel-lab `data/moe-routes` (`fd48d80`, 14,568 tokens, 48
  layers, ids and routing weights) into sparkforge-probes, about 56 MB in Git LFS. The converter script lives beside
  the files.
- **Dependencies:** none new. Block-scaled `mma` needs the `a` target:
  - nvcc 13.0 with `-arch=sm_121a` emitted `compute_121` PTX, and ptxas rejected the instruction (measured).
  - `src/runtime.rs` passes NVRTC `sm_121a`. Whether NVRTC compiles the instruction with that option is unchecked,
    and is task 1.1.
