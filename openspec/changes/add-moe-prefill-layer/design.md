# Design: the whole MoE layer at prefill, routed on the device

## Context

See proposal.md, "Why". Each claim below carries one of these labels:
- **measured:** on spark-5, with the source named;
- **code:** read in this repository;
- **unverified:** arithmetic or inference.

The planning check of 2026-12-24 on SHA-777 holds the full claims table.

- **The routed experts (code, SHA-759).** `moe_prefill::launch` runs `quant_fp4_rows`, `gemm_moe_gate_up_fp4` and
  `gemm_moe_down_fp4` (atomic, BF16 `bf16x2` adds into an accumulator that it never clears) on a `DeviceRoutes`. A
  `DeviceRoutes` is today made only by `DeviceRoutes::upload` from a validated host `RouteTable`. Its fields are private,
  and its doc comment says SHA-777's device-built table needs its own checked constructor.
- **The MoE layer's math (code,** `src/moe.rs`**).** Router logits `l = W_r · x`; the top 10 by a rank key; weights
  `exp(l_i - max)` over the selected sum (`norm_topk_prob`); output `Σ w_i expert_i(x) + sigmoid(x · w_gate) · shared(x)`.
  The decode router sums each logit in f32 (`MOE_ROUTER`, `src/codegen.rs`).
- **The shared expert (code).** It is MXFP8: E4M3 weights with UE8M0 scales per 32 K-values. Decode runs it as W8A16
  (`GEMV_MX8`, `mx8_dot`) from the packed `shared_gate_up.weight` and `.weight_scale` buffers (gate rows, then up
  rows) and from `shared_expert.down_proj.weight` and `.weight_scale` (`src/engine/binding.rs`, `src/engine/weights.rs`).
- **No Flash Next prefill GEMM tiles (code).** `plan::build` notes "prefill GEMM tiles are not planned for this model
  yet" for every hybrid model, so `Plan::gemm` is empty for Flash Next. The BF16 `GEMM` template writes BF16 only.
- **Flash Next has no prefill path (code).** `Runtime::prefill_chunk` runs dense models only (proposal, Non-goals).
- **Grouped layer at 16K (measured,** probes:runs/2026-12-21-SHA-759-grouped-prefill-1729Z**).** 20.87 ms on layer 47's
  routes, with 436 experts touched. Over the whole prompt the touched count per layer is 436–510, median 499.5
  (probes:SHA-759-moe-prefill-routes/README.md).

## Goals / Non-Goals

**Goals:**
- The layer call is the interface a later Flash Next `prefill_chunk` calls once per layer, with the post-norm,
  HyperConnection-mixed rows as `x`.
- The routed-expert timing that SHA-759 measured on one layer, over all 48.

**Non-Goals:**
- Fusing routing into the quantizer or the top-k. That is measured first (see D3).
- A persistent or graph-captured layer. The layer is a sequence of plain launches on one stream.

## Decisions

### D1. The router is a prefill GEMM with an f32 epilogue

The router is `T × 512 × 2,560`, a GEMM at 16K tokens (43 GFLOP per layer). The BF16 `GEMM` template gains an output
type, and only `gemm_moe_router` uses `float`. The mainloop, tile search and checks stay as they are, and the epilogue
stores each f32 accumulator pair without conversion.

- **Why f32:** the decode router ranks f32 logits. Rounding to BF16 (2^-8 relative) would merge or swap near-ties that
  decode keeps apart, so prefill and decode would route a token differently more often than summation order alone
  causes (unverified; the router check reports cutoff ties).
- **Alternatives:**
  - The decode router per token: 16,384 launches' worth of 2.6 MB reads (43 GB per layer).
  - BF16 logits: rejected, see above.
  - A dedicated router kernel: more code for the same mainloop.

### D2. The top-k is one warp per token

Each warp holds one token's 512 f32 logits as 16 64-bit rank keys per lane: the decode router's `rank_key`, logit
order above the inverted id. It finds the top 10 in 10 rounds of a warp-wide max over 64-bit keys. Each round's winner
is removed, and lane 0 writes ids and weights. The weights use the same expression the decode router uses.

- **Why:** keys are unique, so the result is exact and deterministic. The work is about 16K warps × 10 rounds × 5
  shuffle steps (unverified: under 0.1 ms).
- **Alternative:** the decode router's E6 threshold, the 10th of 16 group maxima. It was built for one CTA over one
  row, and at one warp per row the 10 rounds are already short.

### D3. The route table is a counting sort in blocks of 32 tokens

Three kernels, all deterministic:
1. **`moe_route_count`:** one CTA per block of 32 tokens stages the block's 320 ids in shared memory and counts each
   expert's rows into `counts[block][expert]` with shared-memory atomics. A count does not depend on the atomics'
   order.
2. **`moe_route_scan`:** one CTA of 512 threads (thread = expert):
   - each thread turns its column of `counts` into exclusive block offsets, in place, and keeps its total;
   - a block-wide exclusive scan of the totals gives each expert's first row;
   - a second scan of ceil(total / BM) gives each expert's first M-tile;
   - each thread writes its expert's M-tile entries, and thread 0 writes the tile count.
3. **`moe_route_scatter`:** one CTA per block, thread = expert. The thread walks the block's tokens in order. For each
   token whose slots name its expert (at most one slot, since top-k ids are distinct), it writes the row's token and
   weight and the slot's row. The row is the expert's first row plus the block offset plus the thread's running count.

Rows land in expert order, then token order, which is exactly `RouteTable::build`'s stable counting sort, so the
table is bitwise equal (spec: "The device route table equals the host table"). At 16K there are 512 blocks. The scatter
does 512 × 512 threads × 32 token steps of shared-memory compares (unverified: tens of µs).

`DeviceRoutes` gets a second constructor, `DeviceRoutes::build`. It takes the plan's shape and either the layer
call's own top-k output, or ids and weights uploaded after `RouteTable::build` validated them on the host (the replay
path). Nothing else can make one.

- **Alternatives:**
  - An atomic scatter: rows within an expert in arrival order, so tables differ run to run and the bitwise check is
    impossible.
  - SGLang #56196's 32-CTA histogram fused with the quantizer: the same sort, one launch fewer. Deferred until the
    bench shows routing above about 2% of the layer.

### D4. The shared expert's BF16 copy is made on the device and checked by scale range

`SharedBf16::build` runs at MoE prefill setup:
1. It reads every shared-expert scale byte back to the host (about 7.4 MB over 48 layers) and refuses any byte outside
   10..=246.
2. `mx8_to_bf16` then writes `e4m3(w) × 2^(s - 127)` as BF16 by constructing the bits, with no float multiply, so
   flush-to-zero under `--use_fast_math` cannot touch it.

Why the range is exact:
- **Exponent:** nonzero E4M3 magnitudes run from 2^-9 to 448 = 1.75 × 2^8. With s in 10..=246 the products run from
  2^-126 (BF16's smallest normal) to 1.75 × 2^127, below BF16's largest finite value of about 1.99 × 2^127.
- **Mantissa:** E4M3's 3 mantissa bits fit in BF16's 7.
- **NaN:** E4M3 NaN codes map to BF16 NaN, as decode reads them.

The copy is 471,859,200 B for 48 layers. It is made only by the setup, so decode-only runs pay nothing.

- **Alternatives:**
  - Dequantize on the host: 472 MB through host memory on a unified-memory node with a MemAvailable guard, for no gain.
  - A W8A16 MXFP8 GEMM that converts in shared memory: no copy, but it is SHA-776's kernel built twice.
  - Requantize to NVFP4: lossy, rejected.

### D5. The shared output seeds the accumulator, and the routed experts add into it

Order within a layer call:
1. `gemm_moe_shared_gate_up` writes BF16 `[T][1,280]`.
2. `silu_mul` (INTER = 640) writes the activations.
3. `gemm_moe_shared_down` writes BF16 `[T][2,560]`.
4. `moe_prefill_shared_combine`, one warp per token, computes the gate logit `x · w_gate` in f32 and writes
   `bf16(sigmoid(g) × shared_out)` over the accumulator.
5. The routed `down` (atomic) or `moe_prefill_combine` (ordered) adds into it.

- **Why:** no extra pass over `[T][H]` and no clearing of the accumulator; the caller's stale contents never matter.
- **Rounding:** gate·up output, gated product and each routed add round to BF16. Decode rounds the whole sum once.
  The atomic-versus-ordered bound counts the seed's rounding, each row's rounding to BF16 before its add, and the
  running sums' growth past a power of two (spec: the layer check, "Atomic adds round at the running sum").
- **Alternative:** add the shared output last, after the routed sum. That needs a cleared accumulator and one more read
  and write of `[T][H]`.

### D6. One checked layer call over plan-sized scratch

`moe_prefill::layer(e, plan, layer_weights, shared_bf16, x, scratch, acc, mode)` checks every buffer against the
MoE-layer plan's sizes for T, then launches in the order of the spec. `MoePrefillScratch` allocates the plan's sizes
once for the planned T and is reused across layers. The grouped stage reuses SHA-759's `Grouped::bind` on the
device-built `DeviceRoutes`, so its checks stay as they are.

### D7. The plan: three BF16 tiles from the existing search, kept out of `Plan::gemm`

`plan_moe_prefill_layer` runs when `moe_prefill` is planned and the router, gate and shared expert have the formats
the spec names. It calls `plan_gemm` on three synthetic BF16 `Linear`s at M = T, and records:
- the tiles;
- the route block of 32 tokens and the block count;
- the scratch sizes.

The tiles are generated as `gemm_moe_router`, `gemm_moe_shared_gate_up` and `gemm_moe_shared_down`. `Plan::gemm` and
its MXFP8 entries stay untouched, so SHA-776's `gemm_shared_gate_up` keeps its own name and status. K = 640 is a
multiple of both legal BK values (32, 64).

### D8. Verification: staged references and bitwise tables

Each check takes its inputs from the stage before it on the device, so a tie or rounding upstream cannot fail a stage
downstream (as SHA-759 D8 does):
- **Router logits:** checked against f64 with a bound from Σ|w·x|.
- **Top-k:** checked exactly against `moe::route` on the device logits, and against f64-logit routing up to
  `moe::cutoff_ties`.
- **Route table:** checked bitwise against `RouteTable::build`, on every present layer's routes and on the router's own
  ids.
- **BF16 copy:** checked bitwise on synthetic edge codes.
- **Layer:** ordered mode, its output against an f64 reference built from the device's ids and weights, the BF16 shared
  copy and the routed experts.

The layer check uses SHA-759's `Synthetic` experts, with a random shared expert and router of the same widths.

### D9. Bench: routed stages per layer, router and shared once

Router, top-k and the shared expert have the same shapes in every layer and do not depend on routing. They are timed
once per run with weights rotated out of L2 and charged × 48. The route table and the routed stages depend on each
layer's routes, so they are timed per layer, reusing SHA-759's copies rule and kernels generated for 16K. The
printout:
- per-layer rows;
- the sums;
- the bars, labelled "vLLM b12x routed only: 1,766 ms real text (36.8 ms × 48 layers, 14,568 tokens), 1,366 ms random
  tokens (16K)".

Neither bar is for exactly 16,384 real tokens, and the label says so.

### D10. The real-weight check rides on `load-weights`

`load-weights --check-moe-prefill`:
1. after its read-back, builds the BF16 copies for layers 0 and 47;
2. runs one layer call on 64 random unit-RMS rows;
3. runs the decode `moe_router` → `moe_mixed_gate_up` → `moe_mixed_down` chain on each row alone, and compares.

Decode's routed experts are W4A16 and the prefill's W4A4. The first run (probes
`SHA-777-moe-prefill-layer/real-check`) compared against plain decode: the experts matched on all 128 tokens, and the
outputs differed by a median 0.094 and 0.128 of each token's largest value. A host f64 run of both maths on the
checkpoint (`w4a4_gap.py`) gives 0.091 and 0.127: that is the activation-rounding gap, not a kernel error.

The second run fed decode the prefill's rounding (x and the re-rounded SiLU·up) and still failed: median 0.015 and
0.018, largest 0.043. Re-rounding decode's BF16 activation flips E2M1 codes and E4M3 block scales near their thresholds,
and the host model of exactly that gives median 0.011 and 0.019, largest 0.09 and 0.06. So the check is staged, as D8
stages the synthetic checks:
- `gate_up`: decode runs on x rounded to NVFP4 at the layer's gate/up `input_scale` (the shared slot and gate on x);
  each routed slot's stored intermediate row, found through the prefill's route table, is held within 3 steps of
  decode's activation, a step being the block's E4M3 scale times the expert's `down` `input_scale` (one E2M1 code away
  is at most 2 steps, rounding adds at most 1). Values rounded differently are counted.
- `down`: decode's `moe_mixed_down` runs on those stored rows, dequantized, with the shared slot as decode computed it,
  and the ordered-mode output is held below 1/64. The third run held the atomic output to 1/64 and failed 3 tokens of
  layer 0 (largest 0.019, median 0.006 and 0.008): the BF16 adds round at the running sum, and the host model of that
  combine alone gives median 0.006 and 0.008, largest 0.012 and 0.018. So the atomic output is held to the atomic bound
  against the ordered one (gpu-verification "Atomic adds round at the running sum"), as the synthetic layer row does.

The plain W4A16 gap is printed beside them.

## Risks / Trade-offs

- [Layer 47 understates the 48-layer cost] → the bench times every layer; the PR reports the sum, not 48 × one layer.
- [The real-text bar is for 14,568 tokens, the bench for 16,384 (1,816 repeated)] → both are labelled; the per-token
  ratio is reported too.
- [Prefill and decode route a token differently at a near-tie] → inherent to any change of summation order, and vLLM's
  prefill and decode differ the same way. The real-weight check counts and reports tie tokens.
- [BF16 shared expert is about 2× the cost of an MXFP8 GEMM] → about 50–60 ms per prefill (unverified); SHA-776
  replaces it.
- [An unexpected scale byte in a future checkpoint] → refused at setup with the byte named; decode still runs.
- [472 MB more memory with prefill set up] → made only at setup, and counted in the admission figure the setup prints.
- [The real-weight check needs a lane stop] → asked for once, after all GPU checks that fit beside the lane have
  passed.

## Migration Plan

Additive. No existing kernel, plan field or buffer changes meaning:
- the GEMM template's BF16 output is the default, and the dense `gemm_*` sources stay as they are;
- `DeviceRoutes::upload` stays.

Rollback is reverting the change.

## Open Questions

- **Does routing stay under 2% of the layer?** If the bench shows more, fuse the count into the top-k (D3,
  alternatives). That is a follow-up and does not change the specs.
- **Does the router tile search pick a different tile at N = 512 than the dense shapes measured in PR #27?** The tile
  is whatever the search returns; the bench reports its TFLOPS.
