# Proposal: the whole MoE layer at prefill, routed on the device

## Why

SHA-759 built Flash Next's grouped NVFP4 W4A4 routed-expert kernels, but they only run on a route table that the
host builds from routes replayed out of vLLM. Nothing yet runs a Flash Next MoE layer at prefill from its own input.
Three pieces are missing: the router over a chunk, the table built on the device, and the MXFP8 shared expert. The
MoE is the largest part of vLLM's prefill on this GB10:
- **Real text:** b12x takes 36.8 ms per layer for a 14,568-token prompt, about 1.77 s over 48 layers (measured per
  layer, lab REPORT §13.11; the 48-layer total is arithmetic).
- **Random tokens:** 1,366 ms of a 16K prompt, routed experts only (measured, lab REPORT §13.8).

The grouped routed kernels take 20.87 ms per layer at 16K on layer 47's routes (measured,
probes:runs/2026-12-21-SHA-759-grouped-prefill-1729Z), but nobody knows yet what the whole layer costs over all 48
layers.

## What Changes

- **Router at prefill.** A BF16 router GEMM (`gemm_moe_router`) writes **f32** logits for every token of the chunk.
  `moe_prefill_topk` then takes each token's top 10 with the decode router's ranking key and weight formula: softmax
  over the selected logits, an exact tie going to the lower id, and NaN ranked above every number. Logits stay f32
  because the decode router ranks f32 logits; rounding them to BF16 would flip near-ties between prefill and decode.
- **Route table built on the device.** Three kernels build exactly the table SHA-759's kernels read, from a chunk's
  ids and weights:
  - `moe_route_count`: a per-block, per-expert histogram;
  - `moe_route_scan`: expert offsets, block offsets and the M-tile list;
  - `moe_route_scatter`: a deterministic scatter that keeps each expert's rows in token order.

  The result equals `RouteTable::build` on the same ids bitwise, so the SHA-759 kernels and checks apply unchanged. It
  reaches the kernels only through a checked constructor (SHA-759 left `DeviceRoutes` sealed for this).
- **Shared expert at prefill, through an exact BF16 copy.** When the MoE prefill is set up, each layer's MXFP8 shared
  expert (gate·up 1,280 × 2,560 and down 2,560 × 640) is dequantized to BF16 on the device. Before that, every UE8M0
  scale byte is checked to lie in the range where every E4M3 value times the scale is a normal BF16 value (or zero), so
  the copy is exact. Two BF16 prefill GEMMs and SiLU·mul then run on the copy: the same math as decode's W8A16 GEMV, up
  to summation order. The copy is about 472 MB for 48 layers. `moe_prefill_shared_combine` computes the shared gate
  `sigmoid(x · w_gate)` per token and writes the gated shared output into the layer's accumulator, which the routed
  `down` then adds into.
- **One host call per layer.** `moe_prefill::layer` runs router, top-k, route table, shared expert and routed experts
  for up to the planned T tokens, with every buffer checked before the first launch.
- **Planning.** A Flash Next plan with a grouped prefill plan also gets a MoE-layer prefill plan: three BF16 GEMM tiles
  (router, shared gate·up, shared down) from the existing tile search, the routing kernels' block sizes, and the
  layer's scratch sizes. These tiles live in the layer plan, not in `Plan::gemm`. The MXFP8 `gemm_<linear>` entries
  stay planned for SHA-776.
- **GEMM template.** The BF16 prefill GEMM gains an f32-output form, used only by the router.
- **Verification.** `verify --moe-routes` gains:
  - router and top-k checks against an f64 reference, with ties at the cutoff handled;
  - the device route table compared bitwise with the host table, for every layer's replayed routes at 4K and 16K and
    for router-produced routes;
  - the BF16 shared copy compared bitwise with a host dequantization;
  - the whole layer, in ordered mode, against a staged f64 reference;
  - the atomic layer against the ordered one.

  `--bench` reports each stage per layer for all 48 layers' replayed routes at 16K, the sum as MoE ms per 16K prefill,
  and that sum beside the two vLLM bars.
- **Real weights.** A check of one real layer's MoE prefill against the decode MoE kernels, token by token, on the
  loaded checkpoint. This is the real-weight check SHA-759 left to this change. It needs the spark-5 vLLM lane
  stopped, so it runs only with the owner's go-ahead.

## Capabilities

### New Capabilities

None. Every behavior here extends an existing capability.

### Modified Capabilities

- `kernel-planning`: a MoE-layer prefill plan (router and shared-expert GEMM tiles, routing block sizes, scratch).
- `kernel-codegen`: the f32-output GEMM form, the top-k, the three route-table kernels, the MXFP8-to-BF16 copy kernel,
  the shared combine, and the checked layer call.
- `weight-loading`: the shared expert's exact BF16 copy and the scale-range check that guards it.
- `gpu-verification`: the router, route-table, shared-copy and layer checks, the 48-layer bench and its bars, and the
  real-weight layer check.

## Expected effect on GB10

MoE time per 16K-token chunk, for one layer and then for all 48 layers, measured with `verify --bench --moe-routes` on
spark-5 and saved with `tools/save-run.sh`:

- **Routed experts:** about 20.9 ms per layer if every layer behaves like layer 47 (measured). Layer 47 touches the
  fewest experts of any layer (436, against a median of 499.5 over the whole prompt), so the 48-layer sum is expected
  to be above 48 × 20.87 ≈ 1.0 s (unverified). The bench measures it.
- **Router:** 43 GFLOP per layer, about 0.6 ms at the BF16 GEMM's 65–75 TFLOPS (measured at M = 2,048 on other
  shapes, PR #27), so about 29 ms per prefill (unverified arithmetic).
- **Top-k and route table:** about 35 MB of traffic per layer, under 0.3 ms (unverified arithmetic).
- **Shared expert:** 161 GFLOP per layer, about 2.1–2.5 ms on the BF16 GEMM, so about 100–120 ms per prefill
  (unverified arithmetic). SHA-776's MXFP8 GEMM could halve it later.
- **Bars, reported side by side:**
  - vLLM's routed-expert kernel on real text, about 1.77 s over 48 layers for 14,568 tokens;
  - its 1,366 ms on a random-token 16K prompt.

  Only the routed sum compares like for like with either bar; the router and shared expert are separate lines.

The PR records the host, CUDA version, run directory and these numbers. TTFT is not measured.

## Non-goals

- **Flash Next `prefill_chunk` wiring and TTFT.** Flash Next has no prefill path:
  - `Runtime::prefill_chunk` (`src/forward.rs`) runs only dense models;
  - GDN prefill (SHA-778), QSA prefill (SHA-757), the MXFP8 dense GEMMs (SHA-776) and HyperConnection prefill do not
    exist yet.

  Wiring and TTFT go to SHA-914 or a wiring ticket. Chunking a prompt longer than the planned T into calls is the
  caller's job.
- **An MXFP8 prefill GEMM.** The shared expert runs on the BF16 copy until SHA-776 replaces it.
- **Tuning the grouped routed kernels.** `gate_up` runs at 23% of peak and `down` at 10%; SHA-1314 profiles them and
  SHA-1316 carries SHA-759's hardening follow-ups.
- **Fusing the histogram into the top-k or the quantizer** (SGLang #56196, FlashInfer fork #478). The routing kernels
  are expected to be under 2% of the layer; they are measured first.
- **The prefill estimate's MoE terms.** These change when prefill is wired.
- **The MTP layer's experts** (W4A16), which run at decode only.

## Impact

- **Code:**
  - `src/plan.rs`: the layer plan.
  - `src/codegen.rs`: the GEMM output type, the new kernels and their manifest entries.
  - `src/moe_prefill.rs`: the device route table's checked constructor and the layer call.
  - `src/engine/` or a new module: the BF16 shared copy.
  - `src/verify/moe_prefill.rs`: the checks and the 48-layer bench.
  - `knowledge/playbooks/moe-grouped-gemv.md` and `prefill-gemm.md`: the planning check's rows and the measured
    numbers.
- **CLI:** no new flag. `--moe-routes` replays all 48 layer files when they are present, layer 47 alone when only it
  is.
- **Memory:** about 472 MB of BF16 shared-expert copies, made only when the MoE prefill is set up, plus about 350 MB
  of 16K scratch.
- **Data:** the 48 route files already in sparkforge-probes (`SHA-759-moe-prefill-routes/routes`).
- **Dependencies:** none new.
