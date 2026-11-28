# Design

## Context

- **Format.** An MXFP8 weight is E4M3 values (bias 7, no infinity; `0x7f` and `0xff` are NaN) with one UE8M0 scale per 32 inputs. A scale byte `e` means 2^(e − 127), and `0xff` is NaN.
- **Storage.** The checkpoint stores `weight` as `F8_E4M3 [N, K]` and `weight_scale` as `U8 [N, K/32]`, both row-major. The loader copies each to its own buffer as stored (weight-loading, "everything else is copied as stored").
- **Starting point.** The BF16 decode GEMV (8 warps per block, x staged in shared memory, each lane streaming 16-byte chunks of a row-major row) measures 245–251 GB/s on GB10.

## Decisions

### 1. Read the stored layout; no repack

A lane reads 16 consecutive weight bytes, so a warp reads 512 contiguous bytes of one row per load: fully coalesced in row-major order. The NVFP4 GEMV needs a tile layout because its lane-to-element map follows FlashInfer's design; this kernel's map is the identity.

- **Why:** no repack keeps the loader and the reference simple.
- **Effect on the scales:** a lane's chunk lies inside one 32-element scale block (chunk c reads scale byte c/2 of its row). The 32 lanes of a warp read 16 consecutive scale bytes, one cached transaction.

### 2. One row per warp, 8 warps per block

`rows_per_warp` is 1 and the grid is ceil(N/8) blocks of 256 threads.

- **Measured:** in the spark-5 prototype on 16,480 x 2560, 1 row per warp ran at 272 GB/s (40 registers), against 270 for 2 rows (56 registers), 266 for 4 (124) and 258 for 8. Those numbers are with 2 rotated copies; with 16 copies, rows per warp 1 and 2 were both 247–257 GB/s.
- **Why 1:** it is the simplest rule and the lowest register count.
- **No split-K:** every Flash Next MXFP8 shape except `gdn_in_proj_a` and `gdn_in_proj_b` (48 rows each, 0.13 MB, fused into `gdn_in_proj` when formats match) has at least 1,280 rows, so at least 160 blocks.

### 3. Each scale is split between the weights and the chunk sums

Byte e is split into `pre` for each weight and `after` for each 16-element sum (`ue8m0_split`, mirrored by `mx8::scale_split`):

| e | pre | after |
|---|---|---|
| 0–9 | 2^-117 | 2^(e − 10) |
| 10–126 | 2^(e − 127) | 1 |
| 127–254 | 1 | 2^(e − 127) |
| 255 | NaN | 1 |

`part = fma(w * pre, x, part)` per weight, then `t = part * after` per chunk. The chunk adds into an f32 sum when `after` is at least 1 and |t| < 2^100, so a lane's f32 sum stays below 2^100 x K/512 and cannot overflow (codex-review cycle 5: two chunks of 2^127 on one lane did). Every other chunk is redone in f64 from its decoded operands and added to an f64 sum, with range to 2^1023: a tiny scale (`after` < 1), |t| of 2^100 or more (whose f32 rounding the scale would magnify: 1 + 2^-25 at scale 2^127 keeps its 2^102 residual), and a `part` that is not finite. The warp reduces in f32 unless some lane used the f64 sum or holds 2^100 or more. The split itself is branch-free (integer min/max and one select for NaN).

- **Why the split:** neither fixed order is safe across the range (codex-review of #31).
  - Scaling after the dot product overflows f32 for a BF16-max activation (3.39e38) times a weight of 448, even when a scale of 2^-120 makes the true product small.
  - Scaling first overflows for weight 4 times 2^127, even when an activation of 2^-126 makes the true product 8.
  - The module is compiled with `--use_fast_math`, which flushes subnormals to zero, so scale byte 0x00 (2^-127) multiplied into a weight gave 0. A verify probe caught this on spark-5. `pre` ≥ 2^-117 keeps every E4M3 weight (≥ 2^-9) normal after the multiply. For e < 10 the true product is at most 448 x 2^-117 x 2^128 ≈ 2^20, so the larger `pre` cannot overflow.
- **Why every tiny-scale chunk goes to f64:** at scale byte 0x00, two chunks of 2^-127 each are f32 subnormals, flushed to 0, while their sum 2^-126 is normal (codex-review cycle 3).
- **Why an overflowed chunk is redone:** with activations of 2^126, weights 2, 2, -2, -2 in one chunk overflow the f32 sum at the second term although they cancel (codex-review cycle 3).
- **Why f64 only on the rare path:** two chunks of ±2 at scale 2^127 overflow to opposite infinities in f32 and give NaN, although the true sum is 0. Carrying every chunk in f64 cost the small GEMVs about 20% (`shared_down` 187 to 150 GB/s); the f32 path with an f64 fallback costs about 5% on them and nothing measurable on the large ones.
- **Subnormals are kept, not just avoided:** the module is compiled with `--use_fast_math`, so plain f32 ops are emitted with `.ftz`. The kernel's f32 multiplies, FMAs and adds, the warp reduction, and its f32-to-f64 conversions are inline PTX without `.ftz` (`fma_sub`, `mul_sub`, `add_sub`, `f64_sub`). The SASS of `gemv_gdn_in_proj` has no `.FTZ` instruction, and GB10's FMA handles subnormals at full rate (bandwidth unchanged). This covers a subnormal product before a large scale (weight 0.5 x 2^-126 at scale 2^127 is exactly 1) and subnormal chunk sums (codex-review cycle 4). The split still keeps each weight times `pre` normal, which keeps full precision.

### 4. Fusion where formats match in every layer

`gdn_in_proj` and `qsa_in_proj` are planned only when all four members share one format in every layer, and that format has no per-tensor scale (BF16 or MXFP8). An NVFP4 member's global scale would need its own row segment, and its 64-row tiling could be lost (q/k/v and z tile, 16,480 stacked rows do not); BF16 and MXFP8 members keep their K, so the fused GEMV has a kernel whenever they do. Otherwise the members stay separate classes, split by format as today. This mirrors `shared_gate_up`. A per-layer partial fusion would need two shapes of the same op and a loader that stacks some layers but not others; that complexity buys nothing for the reference checkpoint.

### 5. Timing rotates at least 8 copies, with real scales

`verify --bench` rotates MXFP8 weights through max(8, ceil(3 x L2 / bytes)) copies.

- **Why:** with 2 copies of a 43.5 MB matrix (what the 3 x L2 rule gives), the prototype read 270–280 GB/s, and with 1 copy 280. That is above the BF16 GEMV's 245–251 GB/s and at GB10's nominal 273 GB/s, so part of the matrix was still in L2. With 8 or 16 copies the result settles at 247–264 GB/s.
- **Scale bytes:** timed scales are 121..128 repeating (`mx8::bench_scales`), the range of the random operands and of real checkpoints, so each warp step reads scales on both sides of the split. Zero bytes, as first used, timed only the tiny-scale path: the cycle-2 kernel read 262 GB/s on `gdn_in_proj` with zero scales against 244–248 with real ones.
- **Scope:** BF16 and NVFP4 timing are unchanged here. Whether their dense 3 x L2 rotation over-reports in the same way is not checked by this change.

### 6. Alignment

The kernel stages x with 16-byte loads and reads W rows with 16-byte loads, so W and x must be 16-byte aligned, as for the BF16 GEMV: whole allocations or 16-byte-aligned views. Row starts in W are aligned because K is a multiple of 32. No host launcher for MXFP8 GEMVs accepts subviews yet; the runtime that adds one checks the alignment before launch, as `prefill::gemm` does (codex-review cycle 4).

### 7. Probes rewrite one row on the GPU

A probe holds only row 0 (K weight bytes, K/32 scale bytes, K activations). `verify` uploads the random operands once and copies each probe's row over row 0 before its launch, so a tied 128,256 x 4,096 head costs about 4 KB per probe instead of a 525 MB clone (codex-review cycle 5).

### 8. Accuracy contract: f32 accumulation

The GEMV's error is that of f32 accumulation of the scaled products, bounded by f32 rounding relative to the sum of their magnitudes, as for the BF16 and NVFP4 GEMVs. The f64 path keeps sums from overflowing or flushing; it does not promise to recover cancellation below f32 rounding. Two codex-review cycle-7 findings are of that kind and are not fixed:

- 1, 2^-25 and -1 in one chunk at scale 2^127: f32 rounds the chunk to 0, while the exact answer is 2^102. At scale 1 the same terms give 0 in any f32 dot product, the BF16 GEMV included.
- a lane adding 1 to 2^127 before the 2^127 terms cancel across lanes: the 1 is lost even in f64, and the reference keeps it only because its order happens to cancel the large terms first.

Recovering either would need exact or compensated summation of every term, which would make the kernel compute-bound for no checkpoint that exists.

### 9. Timing is capped at 1,024 copies

`verify --bench` rotates at most 1,024 copies, which also bounds the launches. A GEMV too small for that to reach 3 x L2 (under about 74 KB on GB10) is reported as L2-resident and launch-bound instead of as a DRAM figure (codex-review cycle 7: N = 1, K = 32 asked for 2.3 million copies).

## Risks

- **Register growth.** The generated kernel adds bounds checks and a NaN scale path. Mitigation: record its register count from the NVRTC log in the PR.
- **QSA row count.** The engine plan cites 14,592 rows for the fused QSA projections, while the planner derives 13,952 from the config (q with its output gate 12,288, k 512, v 512, indexer 640). The planner's number comes from the config, so it is what the plan uses.
