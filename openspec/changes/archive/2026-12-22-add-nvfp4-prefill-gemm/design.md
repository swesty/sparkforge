# Design: grouped NVFP4 W4A4 prefill GEMMs for routed experts

## Context

See proposal.md, "Why", for the motivation. Each claim below carries one of these labels:

- **measured:** on spark-5, with the source named;
- **code:** read in this repository;
- **unverified:** arithmetic or inference.

- **Expert storage (code).** `src/load_plan.rs` and `src/repack.rs` store each layer's 512 experts once, in the decode
  GEMV's layout:
  - `gate_up` is fused (gate rows, then up rows; 1,280 × 2,560), and `down` is 2,560 × 640;
  - weights are 16 K × 64 N tiles of 512 bytes, in lane order;
  - scales are `(K/16, N)` S0E5M3 bytes (a normal E4M3 byte plus 0x40);
  - global scales are an `[E, 3]` `weight_scale_2` table, and an `[E, 3]` `input_scale` table exists when the format
    is `Nvfp4`.
- **Prefill GEMMs today (code).** The only prefill GEMM is BF16, `gemm_<linear>` (`src/prefill.rs`, kernel-codegen
  "The prefill GEMM computes A times W transposed with mma.sync"). Every NVFP4 linear's GEMM is `planned` with no
  source.
- **The packed-layout probe (measured,** probes:SHA-759-moe-prefill-routes/packed-mma, CUDA 13.0, three runs).
  `packed_mma.cu` reads the decode layout and gives output bitwise equal to the checkpoint-layout kernel, within
  8.2e-8 of f64. With an untuned 128 × 128 × 128 tile, 3 stages and 8 warps, it reaches 201–226 TFLOPS at M = 16,384.
  Against the checkpoint layout, `gate_up` is 10–22% faster and `down` 3–10% slower.
- **Checkpoint scales (measured,** probes:SHA-759-moe-prefill-routes, snapshot `6909a5bed089`):
  - gate/up `input_scale`: one value per layer, the same for all experts;
  - `down` `input_scale`: per expert, 5.1–742.6× apart within a layer;
  - all 7.55e9 expert scale bytes are normal E4M3.
- **Routes (measured,** gb10-kernel-lab `data/moe-routes` at `fd48d80`): one 14,568-token real-text prefill captured
  inside vLLM. Per layer and 4,096-token chunk, a `.pt` dict holds `ids` (int32 [tokens, 10]), `weights` (f32
  [tokens, 10]) and `tokens`. 196 files, 55 MB.

## Goals / Non-Goals

**Goals:**

- The grouped kernels and their checked host launch, built so that SHA-777 only has to fill the route table on the
  device and call them.
- Answers, measured on replayed routes, to the two questions that set the plan's numbers: the combine's raster order
  and accumulator type (D5), and BM (D7).

**Non-Goals:**

- Tuning to FlashInfer's 63–70% of peak. This change reports TFLOPS and per-layer ms; follow-up tickets carry the
  tuning (a persistent scheduler, warp specialization).
- A real-weight check at prefill. Real-weight agreement of prefill against decode belongs to SHA-777, which runs the
  whole layer.

## Decisions

### D1. Quantize each token once per layer, before the gather

`quant_fp4_rows` writes a quantized row for each of the chunk's T tokens, and `gate_up` gathers rows by token index.

- **Why it is exact:** the gate/up `input_scale` is the same for every expert in a layer (measured), so a token's
  NVFP4 row does not depend on which expert reads it.
- **Bytes:** at T = 16,384 the quantized rows are 16,384 × (1,280 + 160) B = 23.6 MB, about the L2's 24 MiB, so the
  gather should mostly hit L2 (unverified). Gathering BF16 rows instead would move 5,120 B per routed row, 3.6× more.
- **Alternatives:**
  - Quantize per routed row inside `gate_up` (FreeToken quantizes once, too): 10× the quantizer work, and it is not
    simpler.
  - A layer-wide maximum scale also works for gate/up, but it is unnecessary here, since the scale is already
    layer-wide.

### D2. Read the decode GEMV's packed experts directly

The probe's recipe:

- **Loads:** a thread (q = lane/4, c = lane%4) does one 128-bit shared load from packed tile
  `ks·4 + 2j + (c>>1)`, offset `nw·256 + q·32 + (c&1)·16`.
- **Registers:** `prmt` with `0x5140` and `0x7362` over (x, z) and (y, w) gives its four B registers. They cover
  N columns q + 16s, which the epilogue relabels.
- **Bank conflicts:** packed tiles sit 544 B apart in shared memory.
- **K order:** inside each 16-value block the order is [0,1,2,3,8,9,10,11,4,5,6,7,12,13,14,15]. The quantizer
  writes activations to match: bytes [0,1,4,5,2,3,6,7] of each 8.

The alternative, a second copy of the experts in the checkpoint's `mma`-friendly layout, needs about 68 GB more, and
there is no room for it.

### D3. Convert scales by subtraction, and refuse layers where that is wrong

- **The conversion:** a normal E4M3 byte b is stored as b + 0x40, so `mma`'s UE4M3 word is the packed word minus
  `0x40404040`: one instruction per 4 scales.
- **Where it is wrong:** zero and subnormal bytes do not survive the subtraction. The loader already reads every scale
  byte while converting, so it counts the non-normal ones per layer (weight-loading delta). The host launch refuses a
  layer whose count is nonzero.
- **Alternatives:**
  - A 256-entry lookup per scale byte costs a shared or constant load in the inner loop, for a case this checkpoint
    never has.
  - Converting scales at load time into a second buffer would add 7.55 GB, and there is no room for it.

### D4. Fused `gate_up`: a 128-wide N-tile is 64 gate and 64 up columns of the same intermediate columns

- **Tiles:** BN = 128 reads packed N-tile i of the gate half and N-tile i of the up half, so the warp holding gate
  column j also holds up column j.
- **Epilogue:** it scales both halves (gate/up `input_scale` times each projection's own `weight_scale_2`), forms
  SiLU(gate) · up in f32, and requantizes with the tile's expert's `down` `input_scale`. Each M-tile belongs to one
  expert, so that is one scalar per tile.
- **Requantization:** the epilogue stages the scaled gate and up accumulators in shared memory (BM × 132 f32, reusing
  the drained pipeline buffers), then each thread forms SiLU(gate) · up for one (row, 16-column block), takes its amax
  and writes the 8 code bytes and the scale byte.
  - The proposal had a quad-shuffle amax with no shared memory. Building it showed that a 16-column block of the
    intermediate spans two warps' columns (nw = 0 and 1 of an N-tile half), and a gate column and its up column sit in
    different warps, so no lane group holds a whole block. The staging is the smallest change that keeps the fusion.
  - Cost: BM × 132 × 4 B is a floor on `gate_up`'s shared memory: 67,584 B at BM = 128, under the 4-stage pipeline's
    84,992 B, so GB10's plans do not change. On a 49,152 B target the 16K plan needs 68,608 B and gets no grouped plan
    and a note; the 4K plan (BM = 64, floor 33,792 B) still fits 3 stages in 46,592 B.
- **Output:** rows go to their sorted row in the D1 layout (`down`'s K order), with no padding rows.

The alternative, a separate SiLU·mul kernel, would write and read a BF16 intermediate of 163,840 × 1,280 × 2 B =
0.42 GB per 16K layer (unverified arithmetic).

### D5. The combine: BF16 atomics in N-group order in production, an ordered path for verification

The user decided on 2026-12-20 that production uses atomics and verification uses a fixed order, run to run.

**Traffic.** Checking the traffic showed that atomics are not automatically cheap. All figures are for a 16K chunk:
R = 163,840 routed rows, hidden H = 2,560, 262.6 GB/s (unverified arithmetic):

| combine | extra DRAM traffic per layer | time |
|---|---|---|
| (a) atomics, M-tiles in expert order, f32 accumulator (168 MB, far over L2) | each add misses L2: up to 1.68 GB read + 1.68 GB written | up to 12.8 ms |
| (a′) as (a), BF16 accumulator (FreeToken) | up to 0.84 + 0.84 GB | up to 6.4 ms |
| (b) atomics, N-group order, f32: G = 1 N-tile, 8 MiB accumulator slice stays in L2 | the 59 MB intermediate is read once per group: 20 × 59 MB + 168 MB final write = 1.35 GB | 5.1 ms |
| (b′) as (b), BF16: G = 2, 10 groups | 10 × 59 MB + 84 MB = 0.67 GB | 2.6 ms |
| (c) ordered: f32 rows stored, then summed in slot order | 1.68 GB written + 1.68 GB read | 12.8 ms (verification only) |

The weights alone take 5.3 ms, so the combine can add half to all of that again.

**First chosen for the spec:** (b), with an f32 accumulator. f32 keeps the sum of 10 terms at full precision; a BF16
accumulator rounds after every add.

**Decision experiment (task 7.3):** time (a), (b) and (b′) on the replayed 16K chunk. Keep (b) unless (b′) is faster
and passes the stage tolerance. If (b′) wins, update the kernel-planning and kernel-codegen deltas: accumulator type
and the G rule.

**Result (measured, 2026-12-21, spark-5 GB10, CUDA 13.0.88; probes:SHA-759-moe-prefill-routes/combine and
`runs/2026-12-21-SHA-759-grouped-prefill-combine-*`):** (b′) is faster and passes, so the spec now says BF16. Each
variant is a patch over the generator, run through `verify --bench --moe-routes` on layer 47's replayed routes.

| variant | `down` ms, 2K / 4K / 16K | layer ms, 2K / 4K / 16K | worst `down` error (TOL 1/64) |
|---|---|---|---|
| (a) f32, expert order | 3.79 / 6.29 / 23.46 | 7.61 / 11.02 / 34.06 | 2.5e-7 |
| (b) f32, N-group order (G 20 / 5 / 1) | 3.17 / 4.50 / 14.21 | 6.94 / 9.33 / 24.36 | 2.5e-7 |
| (c) control: (b) at G 20 / 10 / 2 | 3.67 / 5.50 / 16.10 | 7.44 / 10.49 / 26.19 | 2.5e-7 |
| (d) (b) with one `float2` atomic per column pair | 2.87 / 4.12 / 13.09 | 6.88 / 8.86 / 23.07 | 2.5e-7 |
| (b′) BF16 `bf16x2` atomics, G 20 / 10 / 2 | 2.86 / 4.00 / 11.36 | 6.72 / 8.92 / 21.08 | 8.1e-3 / 1.1e-2 / 4.9e-3 |

- (c) is slower than (b): at G = 2 an f32 slice is 16 MiB, over half the L2, so the halved intermediate reads do not
  pay. (d) shows the scalar atomics' count costs as much as BF16 at 2K and 4K; only at 16K does (b′) pull ahead
  (2.0 ms a layer), from a G = 2 that only a 2-byte accumulator fits in L2.
- BF16's cost is precision: the worst error is 69% of the tolerance (4K), against 2.5e-7 for f32. The BF16 output
  is also the residual stream's type, so SHA-777 needs no f32-to-BF16 pass after the layer.
- The 69% is on random routes and outputs. Review (PR #155, codex fp:15917676051d) showed a worse case: k
  contributions of one sign, each under half a BF16 step of the accumulator, are each rounded away, so the loss is
  bounded by k half-steps (10 x 2^-8 = 3.9% at 1.0), not by the 1/64 stage tolerance. The kernel-codegen delta states
  that bound. The user decided on 2026-12-22 to keep BF16 unless it shows accuracy problems on real outputs.
- Untried: f32 `float2` atomics in N-group order (d) are the fallback if a later golden check (SHA-773) finds BF16
  accumulation too coarse.

**Ordered mode:** the down kernel stores f32 rows, and `moe_prefill_combine` adds each token's 10 rows to its BF16
accumulator row in f32, in slot order, and rounds once. It exists for `verify` and for SHA-773's golden check, where
bitwise repeats matter; its cost does not matter there.

**Alternatives rejected:**

- Token-major `down` (a CTA owns tokens and loops over their experts) re-reads expert weights per token tile, and the
  weights are the dominant bytes.
- Making the ordered path the production path: (c) costs more than every atomic option.

### D6. The route table is the contract with SHA-777

The table (kernel-codegen, "A route table is the grouped kernels' only routing input") holds:

- `row_token[R]`, `row_weight[R]` and `slot_row[T][k]`;
- `tiles[]` entries of (expert, first row, row count), and a device tile count.

The grid uses the plan's bound (kernel-planning, "The grouped grid is bounded"), and blocks past the tile count exit.
Nothing is read back to the host. In this change the host builds the table (`src/moe_prefill.rs`: a stable sort by
expert, then token). SHA-777 builds the same table on the device, so it changes no kernel.

The alternative, a host-sized grid from the actual tile count, needs a device-to-host sync per layer once routing
runs on the device.

### D7. BM follows the average rows per expert; replayed routes set the threshold

- **Padding (measured** on these routes): BM = 128 pads 49.8% of rows at 4K and 20.2% at 14.5K; BM = 64 pads 31.1% and
  10.6%.
- **Re-reads:** BM = 64 also cuts each touched expert into more M-tiles: 5.1 against 2.85 at 14.5K. Each M-tile re-reads
  its expert's weights, from L2 when the tiles of one expert run together.
- **Rule in the spec:** BM = 128 when T · k / E ≥ 256 rows, else 64.
- **Decision experiment (task 7.2):** time both BM on both replayed chunks, and move the threshold if they disagree
  with it.

### D8. Verification works stage by stage, on replayed routes and random weights

- **Routes:** a converter in sparkforge-probes (`SHA-759-moe-prefill-routes/export_routes.py`, CPU, torch) writes
  `routes/l<LL>.bin` per layer. The format is little-endian u32 tokens, u32 k, then i32 ids [tokens, k] and f32 weights
  [tokens, k]. The files are stored in LFS and read with no torch in sparkforge.
- **The 16K chunk** is the real 14,568 tokens plus the first 1,816 repeated. That keeps real skew, at the cost of a
  little extra skew on the repeated tokens.
- **Weights** are random, with the scale spread of D3 and the spec. The kernel's correctness does not depend on the
  values, and the timing does not either: it depends on which experts are touched, and that comes from the real
  routes.
- **The f64 reference is staged,** so that a 16K check is affordable on the CPU:
  - `gate_up` is checked on 8 sampled tokens' full rows and on every row of 16 sampled intermediate columns (4K) or 4
    (16K). That is about 3.6e9 multiply-adds for each chunk (unverified arithmetic: 40,960 × 16 or 163,840 × 4 rows
    × 5,120, plus 8 tokens × 10 experts × 1,280 × 2,560).
  - `down` starts from the kernel's own intermediate bytes, so a column costs 640 multiply-adds per routed row.
  - The quantizer is checked bitwise, everywhere.
- **Why the `gate_up` check compares values, not codes:** an f64 value near an E2M1 rounding boundary can round the
  other way from the kernel's f32 value. Comparing codes would then fail without a bug. Each value is compared with the
  range that rounds to its stored code (halfway to each neighbour, so asymmetric at 2 and 4: PR #155 review cycle 2
  replaced a symmetric half step that let 3.25 pass as 4), and a value just across a boundary is a tiny excess under
  the scaled tolerance.
- **Two refinements from the first GB10 run** (spark-5, 2026-12-21):
  - The quantizer saturates (D9). The random experts' smallest `down` `input_scale` puts a few blocks past 6 × 448
    (1 to 6 values per chunk), where the f64 value was up to 2× the stored bound. In a block whose scale byte is 448,
    a reference beyond the range now compares as the bound.
  - Half a step at the kernel's own block scale would pass a block given too large a scale, since all its codes round
    to 0 within half a step. On the fully checked rows, each block's scale byte must also be within one E4M3 step of
    the f64 scale.

### D9. The host quantizer is the definition

- `fp4::quantize_rows` (f32, round to nearest even, saturating) defines the codes, and the kernel must match it bit for
  bit.
- The order of the f32 operations follows FlashInfer and vLLM's NVFP4 quantizer as far as their source shows. Matching
  vLLM bitwise is not a goal here; matching the checkpoint's math is.

### D10. The generated kernel starts from the probe

The generator emits the probe's `expert_gemm` structure:

- `cp.async` stages of the packed weight tiles and the gathered A rows (80-byte A rows);
- 8 warps of 64 × 32;
- `ldmatrix` for A, and the D2 loads for B.

Shapes are `constexpr` from the grouped plan. The atomic and ordered modes are template instantiations, as the probe's
`STORE` flag was.

## Risks / Trade-offs

- **[NVRTC `sm_121a` may emit PTX that rejects block-scaled `mma`, as nvcc's `-arch=sm_121a` did]** → Task 1.1
  compiles one block-scaled `mma` through the runtime first. If it fails, the runtime gets an option for the
  `compute_121a` virtual architecture (gpu-runtime keeps its contract).
- **[The combine costs more than the weights (D5)]** → The decision experiment picks the order and type on real
  routes. The bench reports the weight floor so the gap stays visible.
- **[The untuned tile is at 40–45% of peak; `down` is 3–10% slower in the packed layout]** → Report, do not gate.
  The `down` scale gather (4 byte loads per word) is the first thing to profile with Nsight Compute.
- **[The routes come from vLLM's router, not sparkforge's (Pearson r = 0.87 per layer)]** → Skew and touched-expert
  counts are close enough for timing. Correctness does not depend on them.
- **[Nondeterministic atomics could make SHA-773's golden check flaky]** → The ordered mode exists for that check.
- **[The ordered mode needs R × H × 4 = 1.68 GB for a 16K chunk]** → It is allocated only by `verify`, under the
  existing MemAvailable guard.

## Migration Plan

None. The kernels are new, decode is untouched, and no existing manifest entry changes status. Rollback is reverting
the PR.
