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

### 3. Where the scale is applied depends on the scale

A scale below 1 multiplies each decoded weight before the FMA with the activation (`part = fma(w * s, x, part)`); a scale of 1 or more multiplies the 16-element partial sum (`acc = fma(part, s, acc)`). Both forms cost one multiply per element and one FMA per chunk.

- **Why:** neither fixed order is safe at both ends of the range. Scaling after the dot product overflows f32 for a BF16-max activation (3.39e38) times a weight of 448, even when a scale of 2^-120 makes the true product small; scaling first overflows for weight 4 times a scale of 2^127, even when an activation of 2^-126 makes the true product 8 (codex-review of #31). With the split, an f32 overflow in either step implies the true product overflows too.
- **Decoding the scale:** 2^(e − 127) is built from bits (`e << 23`), with `e = 0` giving the subnormal 2^-127 (bits `0x00400000`) and `e = 255` giving NaN.

### 4. Fusion where formats match in every layer

`gdn_in_proj` and `qsa_in_proj` are planned only when all four members share one format in every layer. Otherwise the members stay separate classes, split by format as today. This mirrors `shared_gate_up`. A per-layer partial fusion would need two shapes of the same op and a loader that stacks some layers but not others; that complexity buys nothing for the reference checkpoint.

### 5. Timing rotates at least 8 copies

`verify --bench` rotates MXFP8 weights through max(8, ceil(3 x L2 / bytes)) copies.

- **Why:** with 2 copies of a 43.5 MB matrix (what the 3 x L2 rule gives), the prototype read 270–280 GB/s, and with 1 copy 280. That is above the BF16 GEMV's 245–251 GB/s and at GB10's nominal 273 GB/s, so part of the matrix was still in L2. With 8 or 16 copies the result settles at 247–264 GB/s.
- **Scope:** BF16 and NVFP4 timing are unchanged here. Whether their dense 3 x L2 rotation over-reports in the same way is not checked by this change.

## Risks

- **Register growth.** The generated kernel adds bounds checks and a NaN scale path. Mitigation: record its register count from the NVRTC log in the PR.
- **QSA row count.** The engine plan cites 14,592 rows for the fused QSA projections, while the planner derives 13,952 from the config (q with its output gate 12,288, k 512, v 512, indexer 640). The planner's number comes from the config, so it is what the plan uses.
