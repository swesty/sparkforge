# Proposal

## Why

Batch-1 decode on GB10 is limited by DRAM bandwidth, so the bytes read per token set the speed.

- **Where the bytes are:** in Qwen3.8 Flash Next, the MXFP8 projections are the largest share: 3,030 of the 7,338 MB read per decode token (41%). They are the Gated DeltaNet input and output projections, the sparse-attention projections and the shared expert.
- **The gap:** sparkforge has no kernel that reads MXFP8. Every one of these op classes is `planned`, and milestone M2 needs them as standalone kernels that pass `verify --bench`.
- **Also affected:** a dense plan whose tied embedding resolves to MXFP8 prices its head as MXFP8, but today codegen emits a BF16 GEMV for it, which would read MXFP8 bytes as BF16 (the MXFP8 case of SHA-805).

## What Changes

- **MXFP8 decode GEMV (W8A16).** A generated `gemv_<linear>` for every MXFP8 linear with K a multiple of 32. It is one entry point per linear, with every shape a `constexpr`.
  - It reads the checkpoint's own layout: E4M3 weights `[N, K]` and UE8M0 scales `[N, K/32]`, both row-major, exactly as the loader copies them today. There is no repack.
  - Each warp computes one output row, and each lane streams 16 weight bytes per load. `cvt.rn.f16x2.e4m3x2` decodes each pair of weights.
  - The block's power-of-two scale is split between each weight and each 16-element sum, so nothing overflows or flushes to zero early under `--use_fast_math` (design decision 3). Sums accumulate in f32, with an f64 fallback for chunk sums of 2^100 or more, and round once to BF16.
  - The activation vector is staged in shared memory, as in the BF16 GEMV. Activations are not quantized.
- **Fused input projections.** The planner fuses projections that share an input into one GEMV over stacked rows, when every member has the same format in every layer (the rule `shared_gate_up` already follows):
  - `gdn_in_proj`: `in_proj_qkv`, `in_proj_z`, `in_proj_a` and `in_proj_b` (16,480 x 2560 for Flash Next);
  - `qsa_in_proj`: `q_proj`, `k_proj`, `v_proj` and `indexer.index_qk_proj` (13,952 x 2560).

  Only formats without a per-tensor scale fuse (BF16 and MXFP8), so stacking rows is a plain concatenation of weights and of scales. These are the bases for fusions F4 and F6 (M5).
- **Planner.** An MXFP8 GEMV gets 8 warps per block, 1 row per warp and a grid of ceil(N/8). The rule comes from a GB10 prototype in which 1 row per warp was at least as fast as 2, 4 or 8. An MXFP8 linear whose staged activation exceeds the per-block shared-memory limit is noted, as BF16 already is.
- **Codegen.** MXFP8 GEMVs are `generated`, in hybrid and dense plans. A Flash Next plan now generates its GDN, sparse-attention and shared-expert projections as well as its NVFP4 expert GEMVs.
- **Verification.** `sparkforge verify` checks each MXFP8 GEMV against an f64 reference that decodes the E4M3 and UE8M0 bytes itself.
  - The scales include 0x00 (2^-127, an f32 subnormal) and 0x01.
  - Up to twelve probes check each edge scale alone, a BF16-max activation times a small scale, the largest scale times a tiny activation, chunks that cancel at the largest scale, subnormal chunk sums, a chunk that overflows f32 before it cancels, subnormal products before a large scale, a full block at the smallest scale, a large chunk's f32 residual, and two chunks per lane that cancel.
  - With `--bench`, weights rotate through at least 8 copies and at least 3 x L2, with real-range scale bytes. In the prototype, two copies of a 43.5 MB matrix (the 3 x L2 rule alone) left part of it in L2 and read 270–280 GB/s, against 247–257 GB/s with 16 copies.

**Expected GB10 effect.** M2's bar is at least 225 GB/s for GEMVs of 10 MB or more, at an error of at most 1/64. The standalone prototype on spark-5 (CUDA 13.0, 16 rotated copies) measured:

| GEMV | Shape | MB | Prototype GB/s |
|---|---|---|---|
| `gdn_in_proj` | 16,480 x 2560 | 43.5 | 247–257 |
| `qsa_in_proj` | 13,952 x 2560 | 36.8 | ~255 (2 copies) |
| `gdn_out_proj`, `qsa_o_proj` | 2560 x 6144 | 16.2 | 245–256 |

At 250 GB/s the 3,030 MB of MXFP8 projections cost about 12 ms per token. The generated kernels are measured with `cargo run --release --features cuda -- verify configs/qwen3.8-flash-next-nvfp4.json --bench` on spark-5 and recorded in the PR with the host and CUDA version.

## Non-goals

- **Loader stacking for the fused GEMVs.** The loader copies each tensor to its own buffer. Stacking the fused members into one buffer comes with the runtime that launches them (SHA-774).
- **Epilogues:** conv1d, norms, RoPE and KV append after the projections (fusions F4 and F6, M5).
- **PDL** (SHA-750) and **M ≥ 2 decode** (SHA-753, SHA-775).
- **MXFP8 prefill GEMM** (SHA-776) and activation quantization.
- **MXFP8 `lm_head` and HyperConnection weights as a byte-reduction option** (F3, M9). The checkpoint stores both in BF16; this change only stops emitting a BF16 kernel for a head that resolves to MXFP8.
- **The rest of SHA-805:** choosing the head and router kernel by format for formats other than MXFP8.
- **Real-checkpoint MXFP8 checks on the GPU:** these come with the golden diff (SHA-773).

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`: MXFP8 GEMVs get a grid rule, and the GDN and sparse-attention input projections fuse when their formats match.
- `kernel-codegen`: MXFP8 GEMVs become `generated` with a defined layout and math, and hybrid plans generate them.
- `gpu-verification`: MXFP8 GEMVs get their inputs, reference, edge cases and timing. The planned-only refusal scenario moves to a hybrid config with no NVFP4 or MXFP8 projections.

## Impact

- **Source:**
  - `src/plan.rs`: MXFP8 GEMV plan and the two fusions;
  - `src/codegen.rs`: the MXFP8 GEMV template and generated status;
  - `src/verify.rs`: MXFP8 checks and timing;
  - a new `src/mx8.rs`: host-side operands and the f64 reference.
- **Tests:** `tests/plan.rs`, `tests/flash_next.rs`, and a new `tests/mx8.rs`.
- **Plans and manifests:** BF16 plan JSON is unchanged (`tests/golden/*.plan.json`). The Flash Next plan has 6 fewer op classes, and its manifest gains generated MXFP8 entries.
- **Dependencies:** none new. ptxas in CUDA 13.0.88 on spark-5 accepts `cvt.rn.f16x2.e4m3x2` for `sm_121a` (the prototype compiled and ran).
