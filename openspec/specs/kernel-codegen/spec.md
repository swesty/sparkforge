# kernel-codegen Specification

## Purpose

Emits CUDA C++ in which every model dimension is a `constexpr` (`src/codegen.rs`), a kernel
manifest describing how to launch each entry point, and a cache key. Shapes baked in at compile
time let NVRTC unroll loops, keep per-lane state in registers, and drop bounds checks.

## Requirements

### Requirement: Decode kernels are generated with shapes as constexpr

Generation SHALL emit `model.cu` containing `rmsnorm`, `rope_kv_append`, `attn_decode_split`,
`attn_decode_combine`, `residual_add`, `embed_gather`, `argmax_advance`, `silu_mul`, and one
`gemv_<linear>` for each decode GEMV whose status is `generated` (no source is emitted for a
`planned` GEMV), each in its own namespace of `constexpr` dimensions, with `static_assert`s for shape
preconditions (for example `HIDDEN == THREADS * ITERS * 8`, `HD % 32 == 0`, `K % 8 == 0`).

#### Scenario: Different models, different code
- **WHEN** Llama 3.1 8B and Qwen3-30B-A3B are generated
- **THEN** their cache keys differ

### Requirement: Kernel status separates generated code from planned work

Each manifest entry SHALL carry entry name, file, grid, block, dynamic shared memory, argument names
and a status. A GEMV SHALL be `generated` when it has an MXFP8 plan or BF16 weights (or is a
non-MXFP8 `lm_head` or `router`) and its staged activation vector (2*K bytes) fits the 101,376 B
per-block limit, or when its weights are NVFP4 or NVFP4 weight-only and N is a multiple of 64 and K
of 16; otherwise it SHALL be `planned`. Prefill GEMMs follow their own rule.

#### Scenario: Shape too wide to stage
- **WHEN** a config gives `down_proj` K = 65536 (131072 B of staged activations)
- **THEN** `gemv_down_proj` is `planned`

#### Scenario: NVFP4 GEMVs are generated
- **WHEN** Qwen3-30B-A3B is generated with NVFP4 weights
- **THEN** `gemv_qkv_proj`, `gemv_o_proj`, `gemv_expert_gate_up` and `gemv_expert_down` are `generated` with source in `model.cu`, and request no dynamic shared memory

#### Scenario: NVFP4 shape that does not tile
- **WHEN** an NVFP4 linear has N = 2016 (not a multiple of 64)
- **THEN** its GEMV is `planned` with no source

### Requirement: Planned entries have no code and do not run

A `planned` entry SHALL keep its launch configuration in the manifest so later work can fill it in,
SHALL have no CUDA source, SHALL NOT be loaded by the runtime, and SHALL be listed as skipped by
verification. A planned prefill GEMM SHALL appear only as a tile struct in `gemm_tiles.cuh`.

#### Scenario: NVFP4 GEMVs are not claimed
- **WHEN** a dense NVFP4 config has `hidden_size` 2016, so `o_proj` and `down_proj` have N = 2016
- **THEN** `gemv_o_proj` and `gemv_down_proj` are `planned` with no source in `model.cu`, and `gemv_lm_head` is `generated` with source

### Requirement: Generated launches stay within GB10 limits

Every block size SHALL be a multiple of 32 and at most 1024, and no `generated` kernel SHALL request
more dynamic shared memory than the 101,376 B per-block limit.

#### Scenario: Example models
- **WHEN** Llama 3.1 8B and Qwen3-30B-A3B are generated
- **THEN** every block size is a multiple of 32 and at most 1024

#### Scenario: Wide shape
- **WHEN** a config gives `down_proj` K = 65536
- **THEN** no `generated` kernel requests more than 101376 B of dynamic shared memory

### Requirement: RoPE rotates q and k and appends K/V at the position

`rope_kv_append` SHALL rotate q and k in the fused QKV buffer using the NeoX half-split layout, and
append the rotated k and the unmodified v to the caches at the position it reads from device memory.
`attn_decode_split` SHALL attend over positions 0 through that same position.

#### Scenario: Cache slot
- **WHEN** `rope_kv_append` runs at position p
- **THEN** cache slot p holds the rotated k and the unmodified v for every KV head

### Requirement: RoPE inverse frequencies match HF transformers

Inverse frequencies SHALL come from a host-computed `__constant__` table, computed in f32 exactly as
HF transformers does (`1 / theta^(2i/head_dim)`), with Llama 3 scaling applied when configured.

#### Scenario: Llama 3 scaling
- **WHEN** `inv_freq` is computed with llama3 scaling factor 8 and original context 8192
- **THEN** frequencies with wavelength under 2048 tokens are unchanged, those over 8192 are divided by 8, and those between are interpolated

### Requirement: RoPE matches the reference at every position

The angle SHALL be formed in f32 and its sine and cosine computed in double precision, because under
`--use_fast_math` `sincosf` becomes `__sincosf`, whose error grows with the angle.

#### Scenario: Long-context position
- **WHEN** Llama 3.1 8B RoPE runs at position 131071 on a GB10
- **THEN** its error against the f64 reference is at bf16 rounding level (measured 3.8e-3; it was 0.55 with fast-math `sincosf`)

### Requirement: Output is cached by content hash

The cache key SHALL be the first 8 bytes, as 16 hex characters, of SHA-256 over the target arch,
`model.cu` and `gemm_tiles.cuh`. `sparkforge emit` SHALL write `model.cu`, `gemm_tiles.cuh`,
`plan.json` and `manifest.json` into `<out>/<cache_key>/`.

#### Scenario: Emit layout
- **WHEN** `sparkforge emit configs/llama-3.1-8b.json --out build` runs
- **THEN** the four files exist under `build/<16-hex-char key>/`

### Requirement: Hybrid plans generate no kernels until their op classes exist

For a hybrid plan, code generation SHALL emit source only for kernels that exist, each when
planned: NVFP4 GEMVs that tile, MXFP8 GEMVs, HyperConnection mixer kernels, `moe_router`, the MoE
layer's kernels (`moe_mixed_gate_up` and `moe_mixed_down`, or the composed `silu_mul` and
`moe_combine`), the QSA indexer's two kernels and `gdn_recurrence`. Every other op class SHALL be
`planned` with no source. Its cache key SHALL include the plan.

#### Scenario: Flash Next emit
- **WHEN** `sparkforge emit configs/qwen3.8-flash-next-nvfp4.json` runs
- **THEN** its eight GEMVs, `gemv_hc_down_inject`, `gemv_hc_down_final`, `gemv_hc_up`, `moe_router`, `moe_mixed_gate_up`, `moe_mixed_down`, `qsa_index_prep`, `qsa_index_select` and `gdn_recurrence` are `generated`, every other op class is `planned`, and the source contains exactly those seventeen `__global__` functions

#### Scenario: Hybrid without NVFP4 experts
- **WHEN** a hybrid config maps its routed experts to MXFP8 and every other module to BF16
- **THEN** the three HyperConnection kernels, `moe_router`, `qsa_index_prep` and `qsa_index_select` are `generated`; with top-33 routing and a 64-wide indexer head as well, only the three HyperConnection kernels are, and the source contains exactly those three `__global__` functions

### Requirement: The NVFP4 GEMV computes a W4A16 product from the load-time tile layout

An NVFP4 GEMV SHALL read weights in the tile layout of the weight loader (16 K x 64 N tiles of 512 bytes) and per-16 scales as S0E5M3 `(K/16, N)` bytes. Each output row SHALL be the f32 sum over K of E2M1 value times its decoded scale and the row's global scale (applied before the activation multiply) times the BF16 activation, rounded once to BF16. Activations SHALL NOT be quantized and no shared memory SHALL be used.

#### Scenario: Zero and subnormal scales
- **WHEN** a weight's E4M3 scale bytes include 0x00 and the subnormals 0x01 and 0x07
- **THEN** those blocks contribute exactly 0, 2^-9 and 7 x 2^-9 times their codes, as the f64 reference does

#### Scenario: Wide K
- **WHEN** an NVFP4 linear has K = 65536
- **THEN** its GEMV is `generated` with no dynamic shared memory

### Requirement: Fused rows keep their own global scales

A GEMV over several stacked checkpoint tensors SHALL apply each tensor's global scale (`weight_scale_2`) to that tensor's rows only. Fused segments SHALL be q, k, v for `qkv_proj` and gate, up for `gate_up_proj`, `expert_gate_up` and `shared_gate_up`. A grouped expert GEMV SHALL read its global scales from an `[E, 3]` (gate, up, down) table.

#### Scenario: Different gate and up scales
- **WHEN** an expert's gate global scale is 0.01 and its up global scale is 0.02
- **THEN** rows below the expert intermediate size use 0.01 and the remaining rows use 0.02

#### Scenario: One stored expert
- **WHEN** a routed `expert_down` linear has one stored expert and one slot
- **THEN** it still reads the `[E, 3]` table, at column 2 (down), not column 0 (gate)

### Requirement: Split-K partials merge deterministically in one launch

When K is split across blocks, each split SHALL write f32 partials to a workspace, and the last split to arrive for an N tile SHALL sum all of that tile's partials in split order 0, 1, ... and write the output in the same launch. It SHALL then reset the tile's arrival counter to zero. Counters SHALL start zeroed when the workspace is allocated.

#### Scenario: Replay gives identical bits
- **WHEN** the same split-K NVFP4 GEMV is launched twice on the same inputs without clearing its counters
- **THEN** both outputs are bitwise identical

### Requirement: A grouped NVFP4 GEMV covers all active experts in one launch

For a routed-expert linear, one launch SHALL compute every active slot (the model's experts per token). It SHALL read slot s's expert id from a device array, its weights and scales at that expert's offset in the per-layer grouped buffers, and write the slot's N outputs at row s of a `[slots, N]` output. The gate/up GEMV SHALL read one shared activation vector; the down GEMV SHALL read one vector per slot.

#### Scenario: Unordered experts
- **WHEN** a Flash Next `gemv_expert_gate_up` runs with expert ids 17, 3, 511, ... (10 distinct ids in no order)
- **THEN** output row s equals expert id[s]'s product, for each of the 10 slots

### Requirement: RMSNorm and the residual add round like HF transformers

`rmsnorm` SHALL round `x * rsqrt(mean(x^2) + eps)` to bf16 before multiplying by the weight, as HF's
`LlamaRMSNorm` does. `residual_add` SHALL add a bf16 vector into the hidden state in place, summing
in f32 and rounding to bf16.

#### Scenario: Reference agreement
- **WHEN** `verify` checks `rmsnorm` against a reference that rounds before the weight
- **THEN** it passes (measured 3.80e-3 on Llama 3.1 8B), and on every element where rounding before the weight and rounding once give different bf16 values, at least 90% match the first (measured 4138 of 4138)

#### Scenario: Old rounding order
- **WHEN** `rmsnorm` rounds `x * r * w` once at the end
- **THEN** `verify` fails it (measured 0 of 4138 elements matching), although the tolerance alone would pass it

### Requirement: The token is looked up and chosen on the device

`embed_gather` SHALL copy the embedding row named by a token id in device memory. `argmax_advance`
SHALL write the index of the greatest logit (the lowest index on ties; NaN never wins, so negative
infinity can; all NaN gives 0) as the next token, record it at the current position of an output
buffer, and increment the position. A step whose token comes from the previous step SHALL need an
embedding row for every vocabulary index.

#### Scenario: Ties and NaN
- **WHEN** the greatest logit appears twice and NaNs come before it
- **THEN** the lower index wins, it is recorded at the position, and the position advances by one

#### Scenario: NaN and negative infinity
- **WHEN** index 0 is NaN and every other logit is negative infinity
- **THEN** index 1 wins

### Requirement: BF16 prefill GEMMs are generated

A prefill GEMM SHALL be `generated` when its linear's weights are BF16 and its tile divides N and K,
and `planned` otherwise.

#### Scenario: Prefill GEMMs by format
- **WHEN** Llama 3.1 8B (BF16) and Qwen3-30B-A3B with NVFP4 weights are generated
- **THEN** Llama's four `gemm_<linear>` entries are `generated` with source in `model.cu`, and every NVFP4 linear's GEMM is `planned` with no source

### Requirement: The prefill GEMM computes A times W transposed with mma.sync

`gemm_<linear>(A, W, C, M)` SHALL compute C[M][N] = A[M][K] · W[N][K]ᵀ in bf16 with f32 accumulation,
N, K and the tile `constexpr` and the prompt length M an argument: a `cp.async` pipeline of the
planned stages into 16-byte-padded shared memory, `ldmatrix`, `mma.sync m16n8k16`, tiles in the
planned `group_n` order, rows past M zero-filled on load and not stored.

#### Scenario: Ragged prompt
- **WHEN** a GEMM runs with M 37 rows short of the planned length
- **THEN** the rows below M match the reference and the rows past M are left as they were

### Requirement: Prefill GEMMs launch through a checked host call

`prefill::gemm` SHALL launch a GEMM through a `prefill::Gemm`, which binds one `gemm_<linear>`'s tile, manifest entry and function, for M rows with a grid of ceil(M / BM) x N / BN, after checking the stream's context, that A holds M x K elements, W N x K, C M x N, A and W are 16-byte and C 4-byte aligned, and every operand is memory the context can use. It SHALL pass its views to the launch. A larger grid SHALL leave extra blocks idle.

#### Scenario: Misaligned activations
- **WHEN** A is a view one element past an aligned allocation
- **THEN** `prefill::gemm` refuses it before launching

#### Scenario: Manifest grid for a shorter prompt
- **WHEN** a Llama GEMM is launched with the manifest's grid (for M = 2048) and M = 1024
- **THEN** the output matches the reference and rows past 1024 are untouched (without the in-kernel exit, the same launch faulted with an illegal address)

#### Scenario: Raw addresses
- **WHEN** a caller holds operands only as device addresses
- **THEN** it launches with `unsafe fn gemm_raw`, which makes the same checks and documents the lifetime, context and stream-ordering obligations

### Requirement: Prefill attention is causal FlashAttention-2 on mma.sync

`attn_prefill(qkv, k_cache, v_cache, out, M, start, scale_log2)` SHALL compute causal attention for M prompt rows, row r at position start + r over cache positions 0..start + r. It SHALL read Q from the qkv rows and K/V from the decode cache. It SHALL use the planned tiles, Q fragments in registers, a `cp.async` K/V pipeline, `mma.sync m16n8k16` for Q·Kᵀ and P·V, and an fp32 exp2 online softmax.

#### Scenario: Generated for dense models
- **WHEN** a dense BF16 plan is generated
- **THEN** `attn_prefill` is `generated` with the plan's block and dynamic shared memory

#### Scenario: Later chunk
- **WHEN** 128 rows run from position 1000 over a cache that holds positions 0 to 1127
- **THEN** each row matches f64 causal attention over its own prefix

### Requirement: Row-wise kernels run a whole prompt

`rope_kv_append`, `residual_add`, `silu_mul` and `embed_gather` SHALL process row `blockIdx.y`, and `rmsnorm` row `blockIdx.x`. `rope_kv_append` SHALL place row r at position `*pos_p` + r. A decode step launches one row; prefill launches one per prompt token.

#### Scenario: Prompt rows
- **WHEN** `rope_kv_append` runs over M rows with `*pos_p` = s
- **THEN** cache slots s to s + M - 1 hold each row's rotated k and its v, rotated as a decode step at that position rotates them

### Requirement: Prefill attention keeps a future value out of earlier rows

`v_nonfinite` SHALL flag whether the V positions an `attn_prefill` launch reads hold a value that isn't finite. With the flag clear, attention SHALL run unchanged. With it set, each tile's barrier (`__syncthreads_or`) SHALL find such values, zero them, record per dimension the first key with one, and at the end make each row NaN at the dimensions where it attends one, whatever its weight.

#### Scenario: NaN in a future value
- **WHEN** two rows run from position 0 with a finite V at position 0 and NaN in V at position 1
- **THEN** row 0 is bitwise what it is with a finite value there, and row 1 is NaN

#### Scenario: An attended infinity in any launch
- **WHEN** V holds +inf at key 63 (the last key of a 64-key tile), its weight 0 or not, and query 63 runs alone from position 63 and second in a launch from position 62
- **THEN** both give bitwise the same row, NaN at that dimension, and query 62 is unchanged

### Requirement: The MXFP8 GEMV computes a W8A16 product from the stored layout

An MXFP8 GEMV SHALL read E4M3 weights `[N, K]` and UE8M0 scales `[N, K/32]`, both row-major as the checkpoint stores them, with arguments `W, S, x, y`; W and x SHALL be 16-byte aligned. Each output row SHALL be the f32 sum over K of the E4M3 value times its block's scale 2^(e − 127) times the BF16 activation, rounded once to BF16. Scale byte 0 SHALL decode to 2^-127 and 255 to NaN. Activations SHALL NOT be quantized.

#### Scenario: Edge scales
- **WHEN** a weight's scale bytes include 0x00 and 0x01
- **THEN** those blocks contribute 2^-127 and 2^-126 times their values, as the f64 reference does

### Requirement: MXFP8 block scales are applied where f32 cannot overflow or flush early

The GEMV's f32 arithmetic SHALL keep subnormals although the module is compiled with fast math. Each block scale SHALL be split into a factor for each weight, between 2^-117 and 1, and one for each 16-element sum. A chunk SHALL be summed in f32 only when its sum factor is at least 1 and its scaled sum is below 2^100; every other chunk SHALL be redone in f64 from its decoded operands and reduced in f64.

#### Scenario: Subnormal scale
- **WHEN** a row has weight 1 with scale byte 0x00 (2^-127, an f32 subnormal) at an activation of 3.39e38 and zero activations elsewhere
- **THEN** its output is exactly 1.9921875

#### Scenario: BF16-max activation
- **WHEN** a row has weight 448 with scale 2^-120 at an activation of 3.39e38 and zero activations elsewhere
- **THEN** its output is finite and matches the reference (about 1.1e5)

#### Scenario: Largest scale against a tiny activation
- **WHEN** a row has weight 4 with scale 2^127 at an activation of 2^-126 and zero activations elsewhere
- **THEN** its output is exactly 8, although 4 x 2^127 does not fit in f32

#### Scenario: Chunks that cancel
- **WHEN** a row has weights +1, +1, -1, -1 at K 0, 1, 16 and 17 with scale 2^127 and activations of 1 there
- **THEN** its output is exactly 0, although each 16-element chunk scales to ±2^128

#### Scenario: Subnormal chunk sums
- **WHEN** a row has weights 1 at K 0 and 16 with scale byte 0x00 and activations of 1 there
- **THEN** its output is exactly 2^-126, although each chunk scales to the f32 subnormal 2^-127

#### Scenario: A chunk that overflows before it cancels
- **WHEN** a row has weights 2, 2, -2, -2 at K 0 to 3 with scale 1 and activations of 2^126 there
- **THEN** its output is exactly 0, although the chunk's f32 sum reaches 2^128 before the -2 terms

#### Scenario: A subnormal product before a large scale
- **WHEN** a row has weight 0.5 with scale 2^127 at an activation of 2^-126 and zero activations elsewhere
- **THEN** its output is exactly 1, although the unscaled product 2^-127 is an f32 subnormal

#### Scenario: The smallest weight and activation at the largest scale
- **WHEN** a row has weight 2^-9 with scale 2^127 at an activation of 2^-126 and zero activations elsewhere
- **THEN** its output is exactly 2^-8, although the product 2^-135 is an f32 subnormal

#### Scenario: Two chunks per lane that cancel
- **WHEN** a row with K of at least 544 has weights +2, -2, +2, -2 at K 0, 16, 512 and 528 with scale 1 and activations of 2^126 there
- **THEN** its output is exactly 0, although each lane's two chunks of one sign (2^127 each) would overflow its f32 sum

#### Scenario: A large chunk keeps its f32 residual
- **WHEN** a row has weights +1, +1, -1 at K 0, 1 and 16 with scale 2^127 against activations 1, 2^-25 and 1
- **THEN** its output is exactly 2^102, although f32 rounds the first chunk's 1 + 2^-25 to 1

#### Scenario: A full block at the smallest scale
- **WHEN** a row's first 32 weights are 1 with scale byte 0x00 against activations of 1/16
- **THEN** its output is exactly 2^-126

### Requirement: MXFP8 GEMV accuracy is that of f32 accumulation

An MXFP8 GEMV SHALL be accurate to f32 accumulation of the scaled products: its error is bounded by f32 rounding relative to the sum of their magnitudes, as for the BF16 and NVFP4 GEMVs. Cancellation below that bound, within a chunk or between partial sums of very different size, SHALL NOT be required to survive; the f64 path exists to avoid overflow and flush-to-zero, not to add precision.

#### Scenario: Cancellation below f32 rounding
- **WHEN** a chunk holds 1, 2^-25 and -1 times scale 2^127
- **THEN** the output may be 0 rather than the exact 2^102, as an f32 dot product of 1, 2^-25 and -1 is 0 at scale 1

### Requirement: MXFP8 weights never reach the BF16 GEMV

A GEMV whose linear is stored as MXFP8 SHALL use the MXFP8 GEMV whatever its name, `lm_head` included, and SHALL be `planned` with no source when it has no MXFP8 plan or its staged activation exceeds the per-block shared-memory limit.

#### Scenario: MXFP8 tied head
- **WHEN** a tied Llama 3.1 8B spec is resolved with `model.embed_tokens` as MXFP8
- **THEN** `gemv_lm_head` is `generated` from the MXFP8 template with arguments `W, S, x, y`, a grid of 16,032 and 8,192 B of dynamic shared memory

#### Scenario: MXFP8 head with no MXFP8 plan
- **WHEN** the same tied MXFP8 head has K = 4104, which is not whole 32-element scale blocks
- **THEN** `gemv_lm_head` is `planned` with no source, never the BF16 GEMV

### Requirement: The QSA indexer prepares queries and compresses keys like the reference

`qsa_index_prep` SHALL, at `*pos_p`, Gemma-RMSNorm each index-query head with the shared weight (`x·rsqrt(mean x² + eps)·(1 + w)`, to bf16), apply NeoX RoPE to its rotary dims (f32 angle, exact sin/cos) and put the raw key in ring slot pos % R. When pos completes a group, it SHALL write to `comp[pos / R]` the mean of its R raw keys (f32 adds in position order, then a divide by R, rounded, subnormals kept; to bf16), normalized with the key weight and rotated at the group's first position.

#### Scenario: First and last positions
- **WHEN** positions 0 to 7 and 262,136 to 262,143 run in order
- **THEN** the four compressed groups equal the CPU reference bitwise and every query is within one bf16 rounding of it

#### Scenario: Cancelling keys
- **WHEN** a group's raw keys hold 1, 2^-24, -1 and 0 in one coordinate and 0 everywhere else
- **THEN** its representative is exactly 0, as the f32 mean is (an f64 mean would keep 2^-26)

### Requirement: The QSA indexer selects the best groups exactly

`qsa_index_select(q, comp, pos_p, scores, counter, selected)` SHALL score each eligible group, g < min((pos + 1) / R, max groups), as `Σ_h relu(q_h·k_g)/√head_dim`. The last CTA to finish SHALL reset the counter and select the best min(group budget, eligible) groups by score order (NaN above every number, -0 equal to +0), an exact tie going to the lower id. It SHALL write R positions per group in that order, then the trailing tokens of the incomplete group, then -1 up to the width.

#### Scenario: Ties at the threshold
- **WHEN** the key of the 512th-best group is copied into its neighbours by id at 32K and 262K contexts
- **THEN** the lower ids win the remaining slots, exactly as a stable descending sort of the same scores

#### Scenario: Short contexts
- **WHEN** the context is 1 or 5 tokens
- **THEN** the selection is position 0, or group 0's four positions and position 4, padded with -1

### Requirement: The MoE router selects the top-k exactly

`moe_router(W, x, logits, counter, ids, weights)` SHALL compute each expert's logit as an f32 sum, one warp per expert. The last CTA SHALL reset the counter and rank the logits by a key of logit order (NaN above every number, -0 equal to +0) and inverted expert id, so an exact tie goes to the lower id. It SHALL write the top-k ids in rank order, and weights `exp(l - max)` over the sum for the selected (renormalized) or all experts.

#### Scenario: Ties at the boundary
- **WHEN** the k-th expert's router row is copied into its neighbours by id
- **THEN** the lower ids take the remaining slots, as a stable descending sort of the same logits does

### Requirement: A BF16 MoE layer runs in two launches after the router

For a `Bf16Fused` layer, `moe_gate_up` SHALL write `act[s][r] = bf16(silu(g)·u)` from the f32 gate and up sums of expert `ids[s]`'s rows r and I + r, one warp per (r, s). `moe_down` SHALL write `y[h] = bf16(Σ_s w_s·(Wd[ids[s]][h]·act[s]))`, one warp per output row, each slot's dot reduced across the warp before it is weighted and added, slots in order, in f32.

#### Scenario: Qwen3-30B-A3B layer
- **WHEN** the router, `moe_gate_up` and `moe_down` run for Qwen3-30B-A3B
- **THEN** the activations match f64 from the input and the output matches f64 from the GPU's activations

#### Scenario: Cancellation inside one slot
- **WHEN** slot 0's lane partials are +2^30 and -2^30 and slot 1 contributes 1/8, both with weight 1
- **THEN** the output is BF16 1/8

### Requirement: A composed MoE layer combines the routed and shared experts

For a `Composed` layer, `silu_mul` SHALL process every slot (grid y = slots), and `moe_combine` SHALL write `out[h] = bf16(Σ_{s<k} w_s·y[s][h] + sigmoid(x·g)·y[k][h])` in f32, with the slots in order and the gate dot computed by every block in the same order.

#### Scenario: Flash Next layer
- **WHEN** the router, the routed NVFP4 and shared MXFP8 GEMVs, `silu_mul` and `moe_combine` run for Flash Next with expert width 672
- **THEN** each stage matches f64 from the GPU's previous stage

### Requirement: The HyperConnection down kernel combines, normalizes and projects

The down kernel SHALL take `W_down, W_inject, state, block_output, injection, norm_weight, state_out, normalized, y`, all 16-byte aligned. Stream s SHALL be combined as bf16(state[s] + 2 sigmoid(injection[s] / streams) x block_output), or left as the state with no block output, then normalized as bf16(c x rrms x (1 + w)) over that stream. Down rows SHALL be f32 dot products with the normalized streams (`W_down`, then `W_inject`), rounded once to BF16, with no state carried between launches.

#### Scenario: Pending combine
- **WHEN** the down kernel runs with a block output, its injection logits and random state
- **THEN** the combined state, the normalized streams and the down rows match the f64 `GatedResidual` reference within 1/64

#### Scenario: First mixer
- **WHEN** the down kernel runs with no block output, while the block buffer it is not given holds NaN
- **THEN** it normalizes the state as given, the combined state it writes equals the state bit for bit (signed zeros included), and the outputs are finite

#### Scenario: Replay
- **WHEN** the down kernel runs on four inputs in turn, then on the first input again over a NaN-sentinel output
- **THEN** the last output is bitwise identical to the first

### Requirement: The HyperConnection up kernel gates and averages the streams

The up kernel SHALL take `W_up, down, normalized, out`. It SHALL compute b = bf16((d / streams) sigmoid(d / streams)) for the first `lowrank` down outputs d, and output h = bf16(sum over streams s of sigmoid(bf16(W_up[s x hidden + h] . b)) x normalized[s x hidden + h] / streams), without writing the gate logits.

#### Scenario: Up from reference inputs
- **WHEN** the up kernel runs on the reference's BF16 down outputs and normalized streams
- **THEN** its 2,560 outputs match the f64 reference within 1/64

### Requirement: A mixed MoE layer runs in two launches after the router

For a `MixedFused` layer, each launch SHALL put its routed NVFP4 CTAs before its shared MXFP8 CTAs. `moe_mixed_gate_up` SHALL write `act[s][r] = bf16(silu(g)·u)` from unrounded sums, routed warps owning a (gate, up) tile pair of one slot and split, plus `sg = sigmoid(x·g)`. `moe_mixed_down` SHALL write `out[h] = bf16(Σ_{s<k} w_s·y_s[h] + sg·y_sh[h])` from unrounded rows. Each reduce SHALL be done by the last arrival, in a fixed order, and SHALL reset its counter.

#### Scenario: Flash Next layer
- **WHEN** the router, `moe_mixed_gate_up` and `moe_mixed_down` run for Flash Next
- **THEN** the activations match f64 from the input, the output matches f64 from the GPU's activations, every counter is 0, and a repeat launch is bitwise equal

#### Scenario: No arrival waits
- **WHEN** a warp or CTA arrives at a tile counter
- **THEN** it never waits for another, so the grids (206 and 470 CTAs for Flash Next) need no co-residency cap

### Requirement: The F9 epilogues keep finite tails and the shared row's range

SiLU·up in both F9 gate/up epilogues SHALL use the stable form: e = exp(-|g|), then g/(1+e)·u for g ≥ 0 and g·e/(1+e)·u for g < 0. A routed f32 result that is NaN or below the f32 normal range, for g < 0 and u ≠ 0, SHALL be redone in f64. The shared activation SHALL be computed in f64 from the f64 gate/up sums, never narrowed. The shared down rows SHALL stay f64 in the workspace, and be gated and added to the routed sum in f64, rounded once to BF16.

#### Scenario: Stated tails
- **WHEN** a slot's gate sum is -96 and its up sum 2^20, or the shared down row sums to 2^128 with gate 0.5 and every routed activation 0
- **THEN** the activation is about -2.0e-34 (f64 within 1/256, not -0), and the output is the finite BF16 2^127

#### Scenario: Tiny shared operand
- **WHEN** the shared gate and up sums are 2^-150 and 2^90, or 2^80 and 2^-151
- **THEN** the shared activation is BF16 2^-61, or 2^-71

#### Scenario: Close cancellation
- **WHEN** the routed sum is -0.5 and the shared row 1 + 2^-25, or -1 and 2 + 2^-24, with gate 0.5
- **THEN** the output is BF16 2^-26, or 2^-25

### Requirement: A zero shared gate gives the routed sum alone

When the shared gate is 0, the F9 down combine SHALL write the BF16-rounded routed sum without reading the shared row. Its arrivals and counter resets SHALL be unchanged.

#### Scenario: Infinite shared row
- **WHEN** the shared activation is infinite, so every shared down row is inf or NaN, and the gate is 0
- **THEN** each output is the BF16 routed sum

### Requirement: The fused GDN input projection convolves its q, k and v rows

With a GDN plan, `gemv_gdn_in_proj` SHALL take `conv_w`, `conv_in` and `conv_out` after `y`. Each q, k and v row SHALL write `bf16(silu(c0 w0 + c1 w1 + c2 w2 + p w3))`, where `c` are its three stored BF16 inputs (oldest first) and `p` is its BF16 projection, and SHALL write `[c1, c2, p]` to `conv_out`. The z, a and b rows SHALL be stored as projected. `conv_in` and `conv_out` MAY alias.

#### Scenario: Flash Next conv epilogue
- **WHEN** Flash Next is emitted
- **THEN** `gemv_gdn_in_proj` has 7 arguments and convolves its first 10,240 rows

### Requirement: The GDN recurrence follows the fork's gated delta rule

`gdn_recurrence(in, A_log, dt_bias, norm_w, state_in, state_out, y)` SHALL run one CTA per value head: L2-normalize q and k (eps 1e-6 inside the root), scale q by DK^-1/2, set `g = -exp(A_log) softplus(a + dt_bias)` (linear above 20) and `beta = sigmoid(b)`, step the FP32 state as `h = exp(g) h; h += beta (v - h k) k^T`, write `o = bf16(h q)`, then `y = bf16(o rstd w sigmoid(z))`. The state pointers MAY alias.

#### Scenario: Flash Next recurrence
- **WHEN** Flash Next is emitted
- **THEN** `gdn_recurrence` has grid (48, 1, 1), 512 threads and no dynamic shared memory

#### Scenario: The residual comes from the decayed state
- **WHEN** one step runs from a prior state of 1 along the key, with v = 0 and a = b = A_log = dt_bias = 0 (decay and beta both 1/2)
- **THEN** that state element becomes 1/4 (0.2500002 for a unit key, where the L2 eps shows), as the fork's packed decode kernel gives (vLLM `0.1.dev21553+gab86b7073`, `fused_recurrent.py` lines 331-335), not the 0 a residual from the prior state gives

### Requirement: A router without a layer keeps its top-k op planned

In a hybrid plan whose `moe_router` is generated but whose MoE layer is not, `moe_route_topk` SHALL be listed as `planned`.

#### Scenario: MXFP8 routed experts
- **WHEN** a Flash Next variant maps its routed experts to MXFP8, so no layer composes
- **THEN** `moe_router` is `generated` and `moe_route_topk` is `planned` in the manifest

### Requirement: The GDN recurrence's norms and gate stay finite

When a warp's largest |q| or |k| is 2^57 or more, `gdn_recurrence` SHALL scale it by an exact 2^-e before squaring and add eps 2^-2e inside the root. It SHALL form g as `-exp(A_log + log softplus(x))` (log x above 20, x below -20), with x = a + dt_bias kept exact and unoverflowed. Elsewhere the result SHALL match the plain form. The delta-rule update stays plain FP32.

#### Scenario: Huge q, k and gate inputs
- **WHEN** q[0] = 2^64, or k[0] = 2^64, or A_log = 128 with a = -128
- **THEN** the output and the state are finite and match the f64 reference, where an unscaled norm gives 0 and the product exp(A_log) softplus gives NaN

#### Scenario: Gate inputs past or below FP32's reach
- **WHEN** a = dt_bias = 2^127 with A_log = -89, or a = -2^100 and dt_bias = -1 with A_log = 2^100
- **THEN** exp(g) is about 0.469 and 0.692, where an FP32 sum a + dt_bias gives 0 (an infinite x) and 0.368 (the -1 lost before A_log cancels a)

#### Scenario: Infinite gate input
- **WHEN** a = -inf with finite A_log and dt_bias, including A_log = 128
- **THEN** exp(g) is 1 (softplus(-inf) = 0), not NaN: the decay leaves the state as it was and the delta update still applies, so from h[0] = 1 with a unit key, v = 0 and beta = 1/2, h[0] becomes about 0.5000005. The fork's product exp(A_log) softplus(x) gives the same 1 only while exp(A_log) is finite in FP32; at A_log = 128 it is inf x 0 = NaN

### Requirement: The GDN gate's softplus side follows the exact input

`gdn_recurrence` and the f64 reference SHALL hold x = a + dt_bias exactly as k (s + t) and take the log x side when s > 20 / k, or s = 20 / k and t > 0, and the x side when s < -20 / k, or s = -20 / k and t < 0. The kernel uses the FP32 halves (k = 2), formed, summed and compared with subnormals kept under fast math. The reference uses the inputs (k = 1) while the sum and its low part are finite in f64, and the halves where either overflows.

#### Scenario: Gate input just past 20
- **WHEN** a = 20 and dt_bias = 2^-60, so the sum s rounds to exactly 20 and t = 2^-60
- **THEN** the reference takes the log x side, and with dt_bias = 0 (x exactly 20) the general side

#### Scenario: Subnormal gate offset at 20
- **WHEN** a = 20 and dt_bias is the smallest positive f64 subnormal (2^-1074), whose half rounds to 0, or a = -20 and dt_bias is its negative
- **THEN** the reference takes the log x side, and the x side

#### Scenario: Subnormal BF16 gate offset in the kernel
- **WHEN** a = 20 and dt_bias = 2^-130, a BF16 value whose FP32 half is subnormal and would be flushed to 0 by fast math, or a = -20 and dt_bias = -2^-130
- **THEN** the kernel's low part t is 2^-131 (or -2^-131) and it takes the log x side (or the x side), not the general side

#### Scenario: Gate input just past -20
- **WHEN** a = -20 and dt_bias = -2^-60, with A_log = 20
- **THEN** the reference takes the x side, and with dt_bias = 0 the general side

### Requirement: Decode kernels read only weights before waiting for the previous kernel

Every Flash Next decode kernel SHALL call `pdl_entry()` (`griddepcontrol.launch_dependents`, then `griddepcontrol.wait`) before it reads any buffer an earlier kernel in the step writes and before any global write. Before that call a kernel SHALL only load its own weights, into registers or as an L2 prefetch.

#### Scenario: Weights before the wait
- **WHEN** the source of a HyperConnection, MXFP8 or BF16 decode GEMV is read
- **THEN** the code before `pdl_entry()` names no kernel parameter but its weights

#### Scenario: Every other kernel waits first
- **WHEN** the source of any other Flash Next decode kernel is read, the MoE kernels included
- **THEN** `pdl_entry()` is its first statement

### Requirement: Only a wait every thread reaches lists a kernel for PDL

`Generated.pdl` SHALL list every kernel with a wait every thread reaches: a top-level statement of its body, with no `return` before it. A call in a comment, a branch or a nested block SHALL not count, and neither SHALL a commented-out definition of the kernel.

#### Scenario: A commented-out wait
- **WHEN** a decode GEMV's only `pdl_entry();` is inside a `//` or `/* */` comment
- **THEN** the kernel is not in `Generated.pdl`, and the ordering check reports that it never waits

#### Scenario: A wait some threads skip
- **WHEN** a decode GEMV's only wait sits inside `if (threadIdx.x == 0)`, or follows an early `return`
- **THEN** the kernel is not in `Generated.pdl`, and the ordering check reports that it never waits

#### Scenario: Listed kernels exist
- **WHEN** Flash Next's kernels are generated
- **THEN** every entry in `Generated.pdl` is a generated kernel, and every decode launch's kernel is in it

### Requirement: The 12-bit BF16 GEMV gives the BF16 GEMV's bits

For a linear stored in the 12-bit form, the generated decode GEMV SHALL rebuild each weight's exact BF16 bits from
its packed byte, its exponent code and the row's base, take an escaped weight's bits from the escape table, and
accumulate in the same lane ownership and order as the BF16 GEMV of the same shape. Its outputs SHALL be bitwise
equal to that GEMV's on the unpacked weights.

#### Scenario: Bitwise equal outputs
- **WHEN** the 12-bit GEMV and the BF16 GEMV run on the same weights and activation
- **THEN** every output row has the same 16 bits

#### Scenario: Escaped weights
- **WHEN** a row has weights outside its exponent window, including in its first and last columns
- **THEN** the output still equals the BF16 GEMV's bit for bit

#### Scenario: Row widths
- **WHEN** K is 2,560 (two and a half groups of 1,024 columns)
- **THEN** the kernel reads the partial group and its outputs are bitwise equal

### Requirement: A packed linear never reaches the BF16 GEMV

A linear whose weights are stored in the 12-bit form SHALL get the 12-bit GEMV or no generated kernel. A shape the
12-bit GEMV does not support SHALL be refused when the plan is made, not at launch.

#### Scenario: Unsupported width
- **WHEN** `bf12` storage is requested and an eligible linear's K is not a multiple of 512
- **THEN** planning fails, naming the linear and its K

#### Scenario: The manifest names the packed kernel's inputs
- **WHEN** code is generated for a plan with a packed `lm_head`
- **THEN** `gemv_lm_head` takes the packed rows, the row table and the escape table, and the source holds no BF16 GEMV for that linear

### Requirement: The 12-bit HyperConnection down kernel gives the BF16 kernel's bits

For a down linear stored in the 12-bit form, the generated down kernel SHALL rebuild each weight's exact BF16 bits
in registers (an escaped weight from the escape table) and combine, normalize and project with the BF16 down
kernel's arithmetic in its order. The combined state, the normalized streams and the down rows SHALL be bitwise
equal to the BF16 down kernel's on the unpacked weights.

#### Scenario: Bitwise equal outputs
- **WHEN** the 12-bit and the BF16 down kernels run on the same weights, state, block output and injection
- **THEN** the combined state, the normalized streams and every down row have the same bits

#### Scenario: Injection rows
- **WHEN** the kernel runs the rows past the low rank
- **THEN** they are read from the injection matrix's packed rows with that matrix's row table and escapes, and are bitwise equal

#### Scenario: Escaped weights
- **WHEN** a row has weights outside its exponent window, including in the first and last columns of a stream
- **THEN** the row still equals the BF16 kernel's bit for bit

### Requirement: The 12-bit down kernel takes both matrices' packed buffers and loads before its wait

The 12-bit down kernel SHALL take the packed rows, the row table and the escape table of the down matrix and of
the injection matrix (the injection three null for the final mixer) in place of `W_down` and `W_inject`, followed
by the BF16 kernel's other arguments. Each thread SHALL load its packed bytes of the row, and the row's base,
before the dependency wait.

#### Scenario: The weights are requested before the wait
- **WHEN** the kernel is generated
- **THEN** its packed-row loads and its base load come before `pdl_entry()`, and nothing the step writes is read before it

#### Scenario: The final mixer
- **WHEN** `gemv_hc_down_final` is bound
- **THEN** its three injection arguments are null and its 320 rows read the down matrix alone

### Requirement: A packed down linear never reaches the BF16 down kernel

A down linear whose weights are stored in the 12-bit form SHALL get the 12-bit down kernel or no generated kernel.

#### Scenario: The manifest names the packed kernel's inputs
- **WHEN** code is generated for a plan with packed down linears
- **THEN** `gemv_hc_down_inject` and `gemv_hc_down_final` take the packed rows, row table and escape table of both matrices, the source holds no BF16 down kernel, and `gemv_hc_up` is unchanged

### Requirement: Grouped W4A4 prefill kernels are generated from the grouped plan

When the plan has a grouped prefill plan, codegen SHALL generate `quant_fp4_rows`, `gemm_moe_gate_up_fp4`, `gemm_moe_down_fp4` (atomic and ordered modes) and `moe_prefill_combine` with every shape `constexpr`, and list each in the manifest as `generated`. Without a grouped plan, none of them SHALL be listed.

#### Scenario: Flash Next manifest
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is generated
- **THEN** the manifest lists the five entries as `generated`, and the per-linear `gemm_expert_gate_up` and `gemm_expert_down` entries stay `planned` with no source

#### Scenario: Compiles for the FP4 tensor cores
- **WHEN** the generated source is compiled by the runtime for GB10
- **THEN** it compiles with the block-scaled `mma.sync kind::mxf4nvf4 m16n8k64` instruction, and a compile for a target without the `a` suffix is refused

### Requirement: Activations are quantized to NVFP4 once per token

`quant_fp4_rows` SHALL quantize each BF16 row with a global scale g = 1 / `input_scale`: per 16-value block, the E4M3 scale e = E4M3(g x amax / 6), round to nearest even, saturating; each value's code is E2M1(x x g / e), round to nearest even, saturating. A block with e = 0 SHALL get all-zero codes. Codes and scales SHALL equal the host quantizer's bit for bit.

#### Scenario: Ordinary row
- **WHEN** a 2,560-wide BF16 row is quantized with `input_scale` 0.0074
- **THEN** every code and scale byte equals the host quantizer's

#### Scenario: Zero and saturated blocks
- **WHEN** one block is all zeros and another has amax x g / 6 above 448
- **THEN** the first gets scale byte 0x00 and zero codes, and the second scale 448 (0x7E) with saturated codes

### Requirement: Quantized rows are stored in the tensor-core K order

Each quantized row SHALL hold its codes with the bytes of every 8-byte (16-value) block in the order 0, 1, 4, 5, 2, 3, 6, 7, followed by K/16 scale bytes in block order, so that one `m16n8k64` A fragment reads them against the decode GEMV's packed weights without a shuffle.

#### Scenario: Round trip
- **WHEN** a quantized row is read back and its bytes un-permuted on the host
- **THEN** it equals the host quantizer's row in natural K order

### Requirement: A route table is the grouped kernels' only routing input

The grouped kernels SHALL read routing only from a route table on the device. The table holds:
- each sorted row's token and routing weight;
- for each token, the sorted row of each of its k slots;
- one (expert, first row, row count) entry per M-tile, and the tile count.

An expert's rows SHALL be contiguous and cut into M-tiles of at most BM rows.

#### Scenario: Built from routes
- **WHEN** the host builds a table from 4,096 tokens' top-10 ids and weights
- **THEN** it has 40,960 rows, each expert's rows are contiguous and in token order, and each token's 10 slot rows point back to it

#### Scenario: Bad expert id
- **WHEN** a route names expert 512 in a 512-expert model
- **THEN** building the table fails naming the token, the slot and the id

### Requirement: The gate/up kernel fuses SiLU and requantizes per expert

For each M-tile, `gemm_moe_gate_up_fp4` SHALL gather its rows' quantized tokens. It SHALL compute gate and up in f32 with block-scaled `mma`, apply the gate/up `input_scale` and each projection's own `weight_scale_2`, and form SiLU(gate) x up. It SHALL quantize the result as `quant_fp4_rows` does, with the expert's own `down` `input_scale`, into the sorted row.

#### Scenario: Different down scales per expert
- **WHEN** two experts' `down` `input_scale` values differ by 743x
- **THEN** each expert's intermediate is quantized with its own scale, and neither has blocks that saturate because of the other's scale

#### Scenario: Ragged tile
- **WHEN** an expert has 37 rows at BM = 128
- **THEN** its 37 intermediate rows are written and no other sorted row is

### Requirement: The down kernel adds each routed row into the token's accumulator

`gemm_moe_down_fp4` SHALL multiply each sorted row's f32 product by the expert's `down` `input_scale`, its `down` `weight_scale_2` and the row's routing weight. In atomic mode it SHALL add the result into the token's row of a BF16 accumulator, one `bf16x2` reduction to global memory per column pair, in the planned N-group order; it SHALL NOT clear the accumulator.

#### Scenario: Accumulates onto existing values
- **WHEN** the accumulator holds 1.0 everywhere before the launch
- **THEN** every element afterwards is 1.0 plus the sum of that token's 10 weighted expert outputs, within tolerance

### Requirement: The atomic combine's error is bounded by k BF16 half-steps

Each atomic add rounds to BF16, so the atomic path's error per element SHALL be bounded by the sum, over its k adds, of half a BF16 step at that add's result, plus each contribution's own BF16 rounding, and not by the stage tolerance. An add's result is the running sum in the order the atomics land. k same-sign contributions under half a step can all be lost. Production SHALL keep the atomic BF16 path unless SHA-773's golden logprobs show the loss matters.

#### Scenario: Aligned contributions under half a step
- **WHEN** an element at 1.0 receives 10 contributions of 0.0035 each (half a BF16 step above 1.0 is 2^-8)
- **THEN** the atomic path leaves it at 1.0, within the bound of 10 x 2^-8, and the ordered path gives 1.03125

#### Scenario: Cancelling contributions
- **WHEN** an element at 1.0 receives +255, eight contributions of +1, then -255, in that order
- **THEN** the atomic path gives 1.0 against the exact 9: each +1 is lost at the intermediate 256, where half a BF16 step is 1, and the error of 8 is within the bound summed over the ten results (256 nine times, then 1: 9 x 1 + 2^-8 = 9.00390625); with mixed signs an intermediate sum can be far larger than the start or the end, and ten half-steps at 1.0 or at 9 would not cover it

### Requirement: The ordered mode sums each token's experts in slot order

In ordered mode, `gemm_moe_down_fp4` SHALL store each sorted row's weighted f32 output, and `moe_prefill_combine` SHALL add a token's rows to its BF16 accumulator row in slot order 0 to k-1, one f32 add per slot, and round the sum to BF16 once. Two runs on the same inputs SHALL give bitwise identical accumulators.

#### Scenario: Repeat
- **WHEN** the ordered path runs twice on the same chunk and accumulator contents
- **THEN** the two accumulators are bitwise identical

### Requirement: The grouped kernels read the decode GEMV's packed experts

The grouped kernels SHALL read expert weights and scales from the decode GEMV's per-layer buffers in the packed tile layout, with no second copy. They SHALL convert scale bytes from S0E5M3 to E4M3 assuming every scale is normal; the host launch enforces that. A normal E4M3 scale becomes an S0E5M3 byte from 0x48 to 0xbe, and the host launch SHALL refuse a layer with any other scale byte.

#### Scenario: Same buffers as decode
- **WHEN** a layer's grouped launch is bound
- **THEN** its weight and scale arguments are the `gate_up.weight`, `gate_up.scale`, `down.weight` and `down.scale` buffers the decode GEMV reads

#### Scenario: A scale byte above the normal range
- **WHEN** a layer's `gate_up.scale` or `down.scale` holds the byte 0xbf, which the kernels' subtraction of 0x40 would turn into E4M3's NaN, or 0xff
- **THEN** the layer check refuses the layer, naming it and the count of such bytes

### Requirement: A route table is validated before it reaches the device

A route table SHALL reach the device only through a constructor that validates it: every row's token below T, a finite routing weight per row, `slot_row` a permutation of the rows whose slot (t, s) is a row of token t, M-tiles of 1 to BM rows of an expert below E covering the rows in order, no more M-tiles than the plan's M-tile bound for its T, k, E and BM, and each token's k slots in k distinct experts.

#### Scenario: Repeated expert in a token
- **WHEN** a route file gives one token expert 0 in all ten slots
- **THEN** the table is refused naming the token and two of the slots, before `verify --bench` allocates anything

#### Scenario: Route table index out of range
- **WHEN** a valid table's first row is given token T
- **THEN** the upload fails naming the row and the token

#### Scenario: More M-tiles than the bound
- **WHEN** 4,096 tokens route to the same ten experts at BM 64, and each expert's 4,096 rows are split into 128 tiles of 32 rows
- **THEN** validation fails naming 1,280 M-tiles against the bound of 1,152

### Requirement: A grouped launch runs only kernels generated for its plan

The host call SHALL fail before launching unless the engine's compiled source holds the grouped kernels generated for the launch's plan: plans of one model at two chunk sizes share kernel names but not their N group or tile bound.

#### Scenario: Engine built for another chunk size
- **WHEN** an engine compiled for 4,096 tokens (N group 5) is launched with the 8,192-token plan (N group 4)
- **THEN** the launch fails before any GPU work, naming the plan the kernels were not generated for

### Requirement: Grouped prefill launches go through a checked host call

A host call SHALL launch the grouped kernels for T tokens with the planned grid bound, on a checked layer. It SHALL fail before launching when:
- the layer was checked for another expert count or width than the plan's;
- T exceeds the planned tokens, or its M-tiles exceed CUDA's grid height;
- a buffer is shorter than T and the plan need, or misaligned for its copies;
- the route table was built for another T, k, BM or expert count.

#### Scenario: Chunk larger than planned
- **WHEN** a 16,385-token chunk is launched on a plan for 16,384 tokens
- **THEN** the launch fails naming both lengths

#### Scenario: Route table for another expert count
- **WHEN** a table built for 1,024 experts, using expert 512, is launched on a 512-expert plan
- **THEN** the launch fails naming both expert counts

### Requirement: A grouped launch takes a layer's buffers only as a checked layer

A launch SHALL take a layer's six expert buffers only as a checked layer, whose one constructor reads the buffers' scales back once and fails, naming the layer, unless: each buffer is exactly one layer's size and aligned; every `gate_up.scale` and `down.scale` byte is a normal E4M3 scale; every gate and up `input_scale` is one finite, positive value and every `down` one finite and positive; every `weight_scale_2` is finite and positive. No separately built record SHALL stand in for these facts.

#### Scenario: Gate and up input scales differ across experts
- **WHEN** expert 0's gate and up input scales are 0.001 and expert 1's are 0.01
- **THEN** the layer check fails naming expert 1 and both values, whatever another layer's check found

#### Scenario: Layer with a subnormal scale
- **WHEN** a layer's routed-expert scales include one subnormal byte
- **THEN** the layer check fails naming the layer and the count, and nothing is launched

### Requirement: Width variants are separate entries beside an unchanged M = 1 kernel

Each verify width SHALL add an entry named after the M = 1 entry with the suffix `_m<M>`, for example
`gemv_lm_head_m5` or `moe_mixed_gate_up_m8`.

- A width variant SHALL come from a width template that computes each row with the M = 1 kernel's per-row arithmetic:
  the same lane slicing of K, the same K-split, the same multiply-add order and the same cross-lane reduction.
- The M = 1 kernel SHALL keep its entry name, and its source text SHALL be the same whether or not verify widths are
  given.

#### Scenario: Width 5 entries
- **WHEN** Flash Next is generated with `--verify-rows 5`
- **THEN** the manifest lists `gemv_gdn_in_proj` and `gemv_gdn_in_proj_m5`, `gemv_lm_head` and `gemv_lm_head_m5`, and `moe_router_m5`, `moe_mixed_gate_up_m5` and `moe_mixed_down_m5`, each `generated`

#### Scenario: M = 1 kernels unchanged by widths
- **WHEN** Flash Next is generated once without verify widths and once with `--verify-rows 4,5,8`
- **THEN** the source text of every M = 1 kernel is the same in both

### Requirement: Every width variant has a manifest entry

Every width variant SHALL have a manifest entry with its grid, block, dynamic shared memory, status and arguments. A
variant whose plan carries a shared-memory note SHALL be `planned` and have no source.

#### Scenario: A variant over the limit
- **WHEN** a width variant's staged activations exceed 101,376 B
- **THEN** its manifest entry is `planned`, names the shared-memory note, and has no source

### Requirement: Each weight is read once for all rows of a launch

A dense variant SHALL load each weight element from memory once per launch and apply it to all M activation rows.

A routed-expert variant SHALL work from the distinct experts the M rows selected, and SHALL read each distinct expert's
weights once per launch and apply them to every row that selected it. The shared expert SHALL be read once for all M
rows.

#### Scenario: Shared experts across rows
- **WHEN** the width-5 MoE layer runs on five rows whose top-k sets have 33 distinct experts in a layer
- **THEN** that layer's routed weights are read for 33 experts, not 50

### Requirement: Rows are bitwise invariant in the launch width

For every variant, row m of a width-M launch SHALL be bitwise equal to an M = 1 launch on the same input row, whatever
the other M − 1 rows contain. The GDN conv channels are the exception, fixed by a later requirement.

- Row results SHALL NOT depend on reductions across rows.
- The MoE router SHALL select each row's top-k exactly as at M = 1, with the same tie rule.
- The mixed MoE layer SHALL combine each row's experts in that row's slot order, as at M = 1.

#### Scenario: Neighbours do not matter
- **WHEN** row 0 is launched at width 8 once beside seven random rows and once beside seven copies of itself
- **THEN** row 0's output is bitwise identical in both launches and equal to its M = 1 output

### Requirement: The width-M GDN input projection runs the causal conv token by token

`gemv_gdn_in_proj_m<M>` SHALL apply the M = 1 kernel's fused conv1d and SiLU epilogue to its M rows in order, as M
consecutive decode steps would. Row 0 SHALL use the conv state passed in, and row m the state left by row m − 1. The z,
a and b rows SHALL be stored as projected.

#### Scenario: Conv rows match consecutive M = 1 steps
- **WHEN** the width-5 projection runs on five rows from a conv state S
- **THEN** each row's output equals bitwise that of five M = 1 launches run in order from S, each fed the state the previous one wrote

### Requirement: The width-M GDN input projection keeps the conv state after each token

`gemv_gdn_in_proj_m<M>` SHALL write the conv state after each row m as its own block in the M = 1 state layout. A
runtime that accepts j of the M tokens can then pass block j − 1 as the next step's conv state without recomputing
anything.

#### Scenario: Rolling back after three accepted tokens
- **WHEN** the width-5 projection runs from a conv state S and the runtime accepts three tokens
- **THEN** block 2 equals bitwise the state the third of five chained M = 1 launches from S wrote

### Requirement: A linear stored in 12 bits has a 12-bit width variant

When the plan stores a BF16 linear in the lossless 12-bit form, its width variants SHALL read that form and take the
12-bit kernel's weight arguments. Each row SHALL have the bits of the 12-bit M = 1 kernel, which are the BF16 kernel's bits.
A HyperConnection down linear's width variants SHALL be generated whenever its 12-bit M = 1 kernel is. A packed linear
with no 12-bit M = 1 kernel SHALL list its width variants as `planned`.

#### Scenario: lm_head at width 5 in 12 bits
- **WHEN** Flash Next is generated with `--bf16-storage bf12 --verify-rows 5`
- **THEN** the manifest lists `gemv_lm_head_m5` as `generated` with the arguments `P`, `table`, `escapes`, `x` and `y`

#### Scenario: HyperConnection down at width 5 in 12 bits
- **WHEN** Flash Next is generated with the default storage (`auto`) and `--verify-rows 5`
- **THEN** the manifest lists `gemv_hc_down_inject_m5` and `gemv_hc_down_final_m5` as `generated` with the 12-bit HyperConnection down kernel's six weight arguments, then `normalized` and `y`, and the plan has no note that they stay planned
- **AND** with `--bf16-storage checkpoint` both are `generated` with `W_down`, `W_inject`, `normalized` and `y`

### Requirement: The verify MoE layer runs a fixed grid for any distinct-expert count

The width-M router SHALL publish the following:

- each row's top-k ids and weights;
- the distinct experts in ascending id;
- for each distinct expert, the rows that selected it.

The gate/up and down variants SHALL launch a grid sized for U_max, the plan's largest distinct count. Work for distinct
experts beyond the actual count U SHALL exit without reading weights. A launch captured once SHALL therefore be valid
for every U from the experts per token up to U_max.

#### Scenario: Smallest and largest U
- **WHEN** the width-5 layer runs once with five identical rows (U = 10) and once with five rows sharing no expert (U = 50)
- **THEN** both runs use the same grid, and each matches its rows' M = 1 outputs bitwise

### Requirement: The prefill router writes f32 logits

The router GEMM at prefill SHALL compute each token's logit for every expert with the BF16 prefill GEMM's `mma.sync` mainloop and f32 accumulation, and store the f32 sums without rounding them to BF16. Every other prefill GEMM SHALL keep its BF16 output.

#### Scenario: Flash Next router at 16K
- **WHEN** the router GEMM runs for 16,384 tokens
- **THEN** it writes 16,384 × 512 f32 logits, and each matches an f64 reference of the same BF16 inputs within the GEMM's f32 accumulation error

#### Scenario: Two logits less than one BF16 step apart
- **WHEN** two experts' exact logits differ by less than one BF16 step at their magnitude, but by more than their two f32 accumulation error bounds together
- **THEN** the stored logits keep their order, as the decode router's f32 logits do

#### Scenario: Two logits within their error bounds
- **WHEN** experts 7 and 300 have exact logits 1 and 1 + 2^-26, which round to the same f32 value
- **THEN** the stored logits may be equal, and the top-k then gives the tie to expert 7

### Requirement: The prefill top-k ranks every token like the decode router

For each token, the prefill top-k SHALL select the k experts with the largest logits using the decode router's key: logit order with every NaN above every number and -0 equal to +0, with an exact tie going to the lower id. It SHALL write the ids in rank order and the weights `exp(l - max)` over the sum of `exp(l' - max)` for the selected experts (renormalized) or for all experts.

#### Scenario: Tie at the cutoff
- **WHEN** a token's 10th and 11th largest logits are equal, for experts 300 and 7
- **THEN** expert 7 takes the 10th slot

#### Scenario: A NaN logit
- **WHEN** one of a token's 512 logits is NaN and the rest are finite
- **THEN** that expert ranks first and every one of the token's weights is NaN, renormalized or not, as the decode router's are

#### Scenario: Every logit zero
- **WHEN** a token's 512 logits are all zero
- **THEN** each of its ten weights is 1/10 when renormalized and 1/512 otherwise

#### Scenario: Every token the same
- **WHEN** all 4,096 tokens of a chunk have identical logits
- **THEN** every token gets the same ten ids and weights as `moe::route` gives for those logits

### Requirement: The device route table equals the host table

From a chunk's top-k ids and weights, the device SHALL build a route table equal bitwise to the one the host builds from the same ids and weights: each sorted row's token and weight, each slot's sorted row, the M-tile entries in expert order and the tile count. An expert's rows SHALL be in token order whatever the launch's timing.

#### Scenario: A layer's replayed routes
- **WHEN** the device builds the table for 16,384 tokens of layer 0's replayed routes
- **THEN** every field equals the host table's, and a second build is bitwise identical

#### Scenario: Ten experts take every token
- **WHEN** all 16,384 tokens route to the same ten experts at BM = 128
- **THEN** the table has 1,280 M-tiles of 128 rows, within the bound of 1,792

### Requirement: A device-built route table comes only from checked ids

A device route table SHALL be built only:
- from the ids and weights the prefill top-k wrote in the same layer call;
- or from host routes that passed the host table's validation.

Its shape (T, k, BM, experts) SHALL come from the plan.

A table poisoned for verification SHALL be unusable until a rebuild succeeds: reading it back or binding it to a launch SHALL fail.

#### Scenario: Replayed route with a bad id
- **WHEN** a replayed route names expert 512 in a 512-expert model
- **THEN** it is refused on the host, naming the token, the slot and the id, before anything is uploaded

#### Scenario: Ids buffer too short
- **WHEN** a table build for 16,384 tokens is given an ids buffer of 163,839 entries
- **THEN** it fails before launching, naming both lengths

#### Scenario: Poisoned table used without a rebuild
- **WHEN** a table is poisoned and then read back or bound to a grouped launch before any rebuild
- **THEN** both fail, and the same table read back after a rebuild equals the host table

### Requirement: The MoE prefill layer launches through one checked call

One host call SHALL run a layer's MoE for T tokens in this order:
- router GEMM;
- top-k;
- route table;
- the quantizer of x, for all experts;
- shared expert and its gated write;
- grouped `gate_up` and `down`.

It SHALL fail before the first launch when:
- T exceeds the planned tokens;
- a scratch buffer is shorter than the plan's size for T;
- the engine lacks this plan's kernels;
- the shared expert's weights, its GEMM kernels or the expert buffers belong to another layer shape.

#### Scenario: Chunk larger than planned
- **WHEN** 16,385 tokens are passed to a layer call planned for 16,384
- **THEN** it fails before any launch, naming both lengths

#### Scenario: Expert buffer smaller than its check was told
- **WHEN** a layer's `down.weight` holds 4 KiB but its check was given the plan's size
- **THEN** the call fails before any launch, naming the layer, the buffer and both sizes

#### Scenario: Logits buffer one element short
- **WHEN** the logits scratch holds 16,384 × 512 - 1 floats
- **THEN** the call fails before any launch, naming the buffer and both sizes

#### Scenario: Shared weights of another shape
- **WHEN** the shared down projection's scales hold one row fewer than the plan's 2,560
- **THEN** the call fails before any launch, naming the layer, the buffer and both sizes

### Requirement: Two blocks of a grouped prefill GEMM share an SM

`gemm_moe_gate_up_fp4` and both modes of `gemm_moe_down_fp4` SHALL be compiled for two resident blocks per SM: at most 128 registers a thread at 256 threads, with no local memory. The `gate_up` epilogue SHALL hold one f32 per row and intermediate column in shared memory: the gate value, replaced in place by SiLU(gate) x up.

#### Scenario: Registers and shared memory on GB10
- **WHEN** Flash Next's grouped kernels are loaded on GB10 for 2,048 and for 16,384 prompt tokens
- **THEN** each GEMM uses 0 bytes of local memory, and its registers, shared memory and threads let two blocks run on one SM at once

### Requirement: The down kernel waits on no load between its adds

In atomic mode, `gemm_moe_down_fp4` SHALL read all its rows' token indices before its first reduction. Each reduction SHALL be one that returns no value (`RED`, not `ATOM`).

#### Scenario: No load between adds
- **WHEN** Flash Next's source is generated
- **THEN** `gemm_moe_down_fp4` reads the route table's tokens once, ahead of the add loop, and adds with `red.relaxed.gpu.global.add.noftz.bf16x2`

### Requirement: MXFP8 prefill GEMMs are generated from their plan

For each MXFP8 prefill plan, codegen SHALL generate `gemm_<linear>` with N, K, the tile and `group_n` `constexpr`, and one `quant_mx8_rows` shared by all of them, and list each as `generated`. Without such a plan neither SHALL be listed.

#### Scenario: Flash Next
- **WHEN** Flash Next is generated
- **THEN** the manifest lists six MXFP8 GEMMs and one `quant_mx8_rows` as `generated`

#### Scenario: Llama
- **WHEN** Llama 3.1 8B is generated
- **THEN** its source is unchanged

### Requirement: The MXFP8 GEMM multiplies block-scaled E4M3 on both sides

`gemm_<linear>` SHALL compute C[M][N] = A[M][K] · W[N][K]ᵀ, where A and W are E4M3 values each multiplied by its row's UE8M0 scale for its block of 32, with f32 accumulation and one rounding to BF16. W SHALL be in the checkpoint's row-major layout, the one the decode GEMV reads. The result SHALL NOT depend on where the shared-memory buffer starts, beyond its declared alignment. M is an argument.

#### Scenario: Ragged M and N
- **WHEN** `gemm_gdn_in_proj` (N = 16,480) runs with M 37 rows short of the planned length
- **THEN** every row below M matches the reference in all 16,480 columns, and rows past M are left as they were

#### Scenario: Grid for a longer prompt
- **WHEN** a GEMM is launched with the manifest's grid and half the planned M
- **THEN** the extra blocks exit, and the output matches the reference

### Requirement: Activations are quantized to MXFP8 per block of 32

`quant_mx8_rows` SHALL give each block of 32 BF16 values the smallest power-of-two scale, at least 2^-126, that brings its largest magnitude within 448, and scale 1 to an all-zero block. Each value divided by its scale SHALL round to the nearest E4M3, ties to even. Subnormal BF16 inputs SHALL count as zero of the same sign. Inputs SHALL be finite.

#### Scenario: At the top of the range
- **WHEN** a block's largest magnitude is 448, and another's is 450
- **THEN** the first gets scale 1 and code 0x7E for 448 or 0xFE for -448, and the second scale 2 and code 0x76 for 450 or 0xF6 for -450

#### Scenario: Zero block
- **WHEN** a block holds only zeros
- **THEN** its scale byte is 127 and its codes are signed zeros

### Requirement: MXFP8 prefill kernels launch through checked host calls

The host calls for the quantizer and the GEMM SHALL refuse, before launching, a stream of another context, an operand shorter than M and the plan need, an operand misaligned for the kernel's copies (for the GEMM's scales, to the plan's `scale_bytes`), an M of 0 or with M x K or its block count past a 32-bit integer, or memory the context cannot use. They SHALL pass their views to the launch, so that event tracking orders other streams behind it.

#### Scenario: Misaligned activations
- **WHEN** A's values start 8 bytes, or its scales 1 byte, past an aligned allocation
- **THEN** the call fails naming that operand's alignment, before launching

#### Scenario: Scales aligned for smaller copies
- **WHEN** either side's scales start 8 bytes past a 16-byte aligned allocation and the plan's `scale_bytes` is 16
- **THEN** the call fails naming that operand's alignment, before launching

### Requirement: A device launch takes only a layer read from its own buffers

A device launch SHALL take only a layer whose scales the check read from that layer's own buffers; a layer checked with scale contents its caller supplied SHALL be refused before the first launch.

#### Scenario: Scales read from somewhere else
- **WHEN** a device layer is checked with its buffers' true sizes and addresses but with scale contents the caller supplied
- **THEN** the layer call fails before the router launches, naming the layer

### Requirement: The embedding prefill kernel fills every stream and the token history

`embed_prefill` SHALL copy each token's embedding row bitwise into every residual stream of that token's row, and write the token's id at its own position in the token history. It MUST NOT write a row or a position past the chunk.

#### Scenario: Nine tokens from position 14
- **WHEN** it runs for 9 tokens from position 14
- **THEN** positions 14 to 22 of the history hold the ids, and no other position or row is written

### Requirement: The PLE prefill kernels compute what decode computes

For 1 to T tokens from any position, the PLE prefill kernels SHALL decode the packed rows, project them to keys and values, and gate, normalize, convolve and add them to the residual with the BF16 rounding points of the decode kernels. A tap before position 0 SHALL count as zero, and a tap before the chunk SHALL be read from the history ring. The optional pending block output SHALL be added to the residual first, as decode does.

#### Scenario: Chunk that starts mid-prompt
- **WHEN** a chunk starts at position 14 with a full ring
- **THEN** its first 9 tokens read their earlier taps from the ring

#### Scenario: Chunk of one token
- **WHEN** the chunk holds one token
- **THEN** its output and ring match the decode kernels' for that token within tolerance

### Requirement: The PLE history ring advances by the chunk's tokens

After a chunk of M tokens the ring SHALL hold the normalized rows of the last 9 positions at their `position % 9` slots. A chunk shorter than 9 tokens MUST leave the older rows it does not replace, and no ring slot MAY change before the chunk's tokens have read it.

#### Scenario: Chunk shorter than the ring
- **WHEN** a chunk of 8 tokens follows a full ring
- **THEN** 8 slots hold new rows and the ninth is unchanged

### Requirement: Input prefill launches go through checked host calls

The host calls SHALL refuse, before any launch and naming the buffer, a chunk outside 1 to T tokens, a position past the last one, a buffer too short or misaligned for the chunk, and a written buffer that overlaps another buffer of the call. The whole embedding table SHALL count as in use, because an id can name any of its rows.

#### Scenario: Output given as the residual
- **WHEN** the PLE stage's output is the residual buffer
- **THEN** the call fails stating that the output overlaps the residual, and nothing is launched

#### Scenario: Output inside the embedding table
- **WHEN** the embedded rows start in the table's second row
- **THEN** the call fails stating that they overlap the table

#### Scenario: Empty chunk
- **WHEN** the call is given 0 tokens
- **THEN** it fails stating the allowed range

### Requirement: The mixer prefill kernels compute what decode computes

For 1 to T tokens, the mixer prefill kernels SHALL combine the pending block output into the streams, normalize each stream, project down, activate, project up, gate and average with decode's BF16 rounding points, but the one pass applies the norm factor after the down product. Without a pending block output the state SHALL pass through bit for bit. The final mixer has no injection matrix: it SHALL write no injection values. Nothing past the chunk's last token MAY be written in any output.

#### Scenario: First mixer
- **WHEN** a mixer has no pending block output and its state holds -0
- **THEN** the combined state has the input's bits

#### Scenario: Chunk of 100 tokens
- **WHEN** the chunk ends inside a 128-token tile
- **THEN** rows 100 and up of the state, factors, activated rows, injection and output keep their values

### Requirement: The down partial sums do not depend on block order

The last of a token tile's stream blocks to finish SHALL add the partial sums in stream order, so that repeated runs give the same bits. The arrival counters SHALL return to zero by themselves.

#### Scenario: Two runs
- **WHEN** the same chunk runs twice
- **THEN** the outputs are bitwise equal

### Requirement: 12-bit down weights are rebuilt before the mixer reads them

When the plan stores the down weights in 12 bits, `hc_prefill_unpack` SHALL rebuild one mixer's BF16 down and injection weights bitwise, escapes included, in the order the mixer's kernels read them. It SHALL be generated only for such a plan.

#### Scenario: Escapes at stream boundaries
- **WHEN** the packed rows hold escapes at every stream's first and last column and one row at the escape limit
- **THEN** the rebuilt weights equal the originals bitwise, in rows and in the order of the one pass's steps

#### Scenario: BF16 storage
- **WHEN** the plan keeps the checkpoint's BF16 down weights
- **THEN** no unpack kernel is generated, and the exact down kernel reads those weights directly

### Requirement: Mixer prefill launches go through checked host calls

The host calls SHALL refuse, before any launch and naming the buffer, a chunk outside 1 to T tokens, a buffer too short or misaligned for the chunk, and a written buffer that overlaps another buffer of the call. A mixer SHALL be refused when only one of its injection matrix and its injection output is given.

#### Scenario: Output given as the state
- **WHEN** the combined state is written to the input state's buffer
- **THEN** the call fails stating that the two overlap, and nothing is launched

#### Scenario: Injection output without its matrix
- **WHEN** the final mixer is given an injection output
- **THEN** the call fails stating that both or neither are needed

### Requirement: QSA prefill kernels leave decode's caches

For 1 to T tokens from any position, `qsa_prefill_prep` SHALL append K and V in FP8, write the compressed key of every group the chunk completes and update the raw key ring with the bits that the decode kernels leave when they run the same tokens one by one. It SHALL write nothing before the chunk's first position or after its last.

#### Scenario: Chunk that starts inside a group
- **WHEN** a chunk starts at position 5,002
- **THEN** the group's compressed key uses the ring's keys for positions 5,000 and 5,001

#### Scenario: Decode continues
- **WHEN** 100 tokens run as one chunk and again token by token
- **THEN** the ring, the compressed keys, K and V are bitwise equal

### Requirement: The prefill selection is the decode selection

`qsa_prefill_select` SHALL give each token the 512 complete groups that end at or before it with the largest scores, NaN first and ties to the lower group id, or all of them when there are no more than 512. It SHALL always add the incomplete group at the token's own position. Its output SHALL be one list per 4 tokens, each entry naming a group once with the tokens that selected it, in an order that does not vary between runs.

#### Scenario: Ties at the last place
- **WHEN** several groups share the score of the 512th place
- **THEN** the lower ids are selected

#### Scenario: Short context
- **WHEN** no token of a block has more than 512 complete groups before it
- **THEN** all of them are selected and the block computes no score

### Requirement: Prefill attention reads only what a token selected

`qsa_prefill_attention` SHALL compute, for each token, decode's gated attention over that token's selected positions up to its own, with K and V read in FP8. It SHALL scale the FP32 dot product, as decode does, and not the query before it. Bytes past the token count or the end of a list SHALL NOT be read as K or V.

#### Scenario: Unwritten cache after the chunk
- **WHEN** the cache holds NaN bytes after the chunk's last position
- **THEN** every output value is finite

#### Scenario: NaN value that one token of a block selected
- **WHEN** V holds a NaN byte at a position that only some of a block's tokens selected
- **THEN** that dimension is NaN in the outputs of those tokens and heads, and every other output keeps its bits

#### Scenario: Exactly equal scores
- **WHEN** the dot products of a query with two selected keys both cancel to zero
- **THEN** both positions get the same weight

### Requirement: QSA prefill launches go through checked host calls

The host call SHALL refuse, before any launch and naming the buffer, a chunk outside 1 to T tokens or past the model's positions, a buffer too short or misaligned for the chunk, and a written buffer that overlaps another buffer of the call.

#### Scenario: Chunk past the last position
- **WHEN** 2 tokens start at position 262,143 of 262,144
- **THEN** the call fails naming the model's positions, and nothing is launched

#### Scenario: One buffer for K and V
- **WHEN** the value cache is the key cache's buffer
- **THEN** the call fails stating that the two overlap

### Requirement: The GDN prefill kernel computes what decode computes

For 1 to T tokens, `gdn_prefill` SHALL give the outputs and FP32 state that `gemv_gdn_in_proj`'s convolution and
`gdn_recurrence` give token by token, within tolerance. Its input SHALL be the projection's rows before the convolution. It
SHALL round to BF16 where decode does: after the SiLU, the core output `o`, and `y`. It MAY round state-update operands to
TF32. It SHALL NOT write past the chunk's last row.

#### Scenario: Chunk whose length is not a multiple of 16
- **WHEN** a chunk holds 17 tokens
- **THEN** 17 output rows are written, the state is the one after token 17, and the row after them is untouched

#### Scenario: Chunk that starts mid-prompt
- **WHEN** a chunk starts from the state an earlier chunk left
- **THEN** its first three tokens convolve with that chunk's last raw projection rows

#### Scenario: Chunk split at a block boundary
- **WHEN** 100 tokens run as one chunk, and as a chunk of 48 followed by one of 52
- **THEN** the outputs, the state and the convolution state are bitwise equal

### Requirement: The GDN prefill call leaves decode's state

After a chunk, the layer's recurrent state SHALL hold the FP32 `[HV][DV][DK]` state in place, and its convolution state the
last three raw BF16 projections of each q, k and v channel in decode's `[channel][3]` layout, oldest first. Blocks SHALL
write the new convolution state to a separate tail, which the call then copies, because value heads that share a key head
read the same q and k channels.

#### Scenario: Chunk shorter than the convolution's reach
- **WHEN** a chunk holds one token
- **THEN** each channel's convolution state is its two newest earlier values followed by the token's projection, bitwise as decode leaves it

#### Scenario: Decode continues after a chunk
- **WHEN** a decode step runs after a chunk of 100 tokens
- **THEN** its output matches the one after 100 decode steps within tolerance

### Requirement: The GDN prefill call refuses unusable buffers

Before launching, the call SHALL refuse a chunk of 0 tokens or more than planned, a buffer that is too small, null,
misaligned or wraps past the end of memory, and a written buffer that overlaps any other. The error SHALL name the buffer.

#### Scenario: Tail over the convolution state
- **WHEN** the convolution tail overlaps the layer's convolution state
- **THEN** the call fails before any launch and names both buffers

#### Scenario: Short output
- **WHEN** the output buffer holds one row less than the chunk
- **THEN** the call fails before any launch, and names the output, its bytes and the bytes needed

### Requirement: The GDN prefill kernel's norms and gates stay finite

`gdn_prefill` SHALL match decode's results for q or k elements of 2^57 or more, for outputs whose squares pass FP32, and for
every gate input `gdn_recurrence` covers, at any place in a 16-token block. A decay that underflows FP32 SHALL count as 0
and SHALL NOT change the decays of the tokens after it.

#### Scenario: Extreme token inside a block
- **WHEN** token 5 of a block has q[0] = 2^64, or k[0] = 2^64, or A_log = 128 with a = -128, and the other tokens are ordinary
- **THEN** every output of the block and the state are finite and match the f64 reference

#### Scenario: Full decay followed by ordinary tokens
- **WHEN** token 3 has a = 2^100, so its decay is 0, and tokens 4 to 15 have ordinary gates
- **THEN** the outputs of tokens 4 to 15 match the f64 reference, where a plain running sum of the exponents loses their decays

### Requirement: The GDN prefill kernel states where its block form ends

`gdn_prefill` SHALL be exact to tolerance while the largest state value times the largest scaled q or k value stays below
2^120. Errors SHALL scale with the largest state value a head held during a block, so where updates (not the decay) shrink a
head's state by more than 32 times within a block, `gdn_prefill` MAY differ from decode by more than the tolerance relative
to the new state. The kernel's documentation SHALL say so.

#### Scenario: An update that cancels a large state value
- **WHEN** a state row holds 2^24 and 2^-4 and one token's update cancels the 2^24
- **THEN** the new state is finite and within 1/64 of 2^24, and the decode kernel remains the one that keeps the 2^-4 exactly

### Requirement: The GDN prefill kernel states what TF32 costs a cancelling query

`gdn_prefill` rounds the state to TF32 for its products. Where every output of a head cancels to less than about 2^-11 of its
terms `h_i q_i`, that rounding can be as large as the output, and `gdn_prefill` MAY differ from decode by up to the whole
output. The kernel's documentation SHALL say so.

#### Scenario: A state that differs from its cancelling value by 2^-12
- **WHEN** a head's state rows are all [1 + 2^-12, -1, 0, ...] and one token's q has equal values in those two columns
- **THEN** decode gives a small output that the output norm scales up, `gdn_prefill` may give 0, and the documentation names the case

### Requirement: The GDN prefill kernel's two warp groups meet at unaligned barriers

Barriers that the state warps and the preparation warps reach in different code SHALL NOT use PTX's `.aligned` form, which
requires every thread of the block to execute the same barrier instruction.

#### Scenario: Emitted source
- **WHEN** the Flash Next source is generated
- **THEN** no barrier inside `gdn_prefill`'s two branches is `.aligned` or `__syncthreads()`

### Requirement: The width-M HyperConnection down combines and normalizes each token once

The width-M HyperConnection down SHALL run as two kernels. `hc_down_pre_m<M>` SHALL compute each token's combined state
and normalized streams once, for both down linears. The row kernels `gemv_hc_down_*_m<M>` SHALL then project the
normalized streams, loading each weight once for all M tokens. Each token's outputs SHALL have the bits of the M = 1 down
kernel run on that token alone.

#### Scenario: Width 5 kernels
- **WHEN** Flash Next is generated with `--verify-rows 5`
- **THEN** the manifest lists one `hc_down_pre_m5`, `generated`, with a grid of 20 blocks of 320 threads and the arguments `state`, `block_output`, `injection`, `norm_weight`, `state_out` and `normalized`
- **AND** `gemv_hc_down_inject_m5` and `gemv_hc_down_final_m5` take their weights, `normalized` and `y`

#### Scenario: Same bits as M = 1 per token
- **WHEN** the two width-8 kernels run on 8 tokens, with or without a pending combine
- **THEN** each token's three outputs equal the M = 1 down kernel's on that token, bit for bit

#### Scenario: No verify width
- **WHEN** Flash Next is generated without `--verify-rows`
- **THEN** the manifest lists no `hc_down_pre_m<M>`

### Requirement: The width-M HyperConnection down does not declare step inputs constant

Neither kernel of the width-M HyperConnection down SHALL declare a buffer that an earlier kernel of the step writes as
`const T* __restrict__`. The assembler may move a load of such a parameter above the wait on the previous kernel. The
kernels' weights MAY be declared so.

#### Scenario: Step inputs are plain pointers
- **WHEN** the source of the width down kernels is read for any width from 2 to 8, in either storage
- **THEN** `state`, `block`, `inj` and `normed` are declared `const bf16*` without `__restrict__`, and none is named before `pdl_entry()`

### Requirement: The 12-bit HyperConnection down row kernel decodes each weight once per launch

The width-M row kernel for a down linear stored in 12 bits SHALL rebuild each weight's exact BF16 bits once per launch,
before it waits on the previous kernel, and use them for all M tokens. Each token SHALL get the BF16 row kernel's
projection in its order.

#### Scenario: Same bits as the 12-bit M = 1 kernel
- **WHEN** the 12-bit width-8 down kernels run on 8 tokens
- **THEN** each token's three outputs equal the 12-bit M = 1 kernel's on that token, bit for bit

#### Scenario: Escapes decoded once
- **WHEN** a packed row has escaped weights, including in the first and last columns of a stream
- **THEN** every token of the row kernel gets the escaped weight's bits, read once per launch

### Requirement: The shared expert at prefill runs on the checkpoint's MXFP8 weights

At prefill the shared expert SHALL read the MXFP8 weight bytes that decode reads, with no other copy of them. For each token it SHALL quantize x to MXFP8, run the gate·up GEMM, take SiLU of gate times up rounded to BF16, quantize that, and run the down GEMM. Its output SHALL be gated by `sigmoid(x · w_gate)`, with x in BF16, and written into the layer accumulator before the routed experts add into it.

#### Scenario: Shared gate closed
- **WHEN** a token's shared gate logit is -200 and its shared output is finite
- **THEN** the token's layer output equals its routed sum alone

#### Scenario: Shared output seeds the accumulator
- **WHEN** a layer call whose shared and routed contributions are all finite starts on an accumulator holding NaN
- **THEN** no NaN reaches the output, because the gated shared output overwrites the accumulator before any routed add

#### Scenario: Flash Next's kernels
- **WHEN** Flash Next is generated with a MoE-layer prefill plan
- **THEN** the manifest lists `quant_mx8_fp4_rows_gate`, `gemm_shared_act`, `gemm_shared_down_gated`, `gemm_shared_gate_up`, `gemm_shared_down` and `quant_mx8_rows` once each, and no BF16 GEMM of the shared expert and no kernel that copies its weights

### Requirement: The shared expert at prefill runs in three launches

A layer call SHALL launch three kernels for the shared expert, in this order:
- `quant_mx8_fp4_rows_gate`: x to MXFP8, x to the routed experts' NVFP4 rows, and each token's sigmoid gate;
- `gemm_shared_act`: gate·up, SiLU(gate) × up, and that activation in MXFP8;
- `gemm_shared_down_gated`: down, times the token's gate, into the accumulator.

The results SHALL equal those of the separate steps bit for bit: gate·up, the activation and the down output are each rounded to BF16 before their next use.

#### Scenario: Ragged token count
- **WHEN** the three kernels and the separate steps run on the same x and weights for 4,097 tokens
- **THEN** the quantized x, the quantized activation and the accumulator are byte-identical, and rows past 4,097 are left as they were

#### Scenario: Extreme rows
- **WHEN** x holds a row of zeros, a row near 1e-30, a row near 1e30, and rows whose gates are 0 and 1
- **THEN** the outputs are still byte-identical

#### Scenario: Two blocks per SM
- **WHEN** the two folded GEMMs are loaded on GB10
- **THEN** each uses at most 128 registers a thread and the shared memory of its plan, and two blocks of it run on one SM at once

### Requirement: Folding leaves the plain MXFP8 GEMMs unchanged

The source generated for `gemm_<linear>` of every MXFP8 prefill plan SHALL NOT depend on whether folded kernels are generated.

#### Scenario: GDN and QSA projections
- **WHEN** Flash Next is generated with and without a MoE-layer prefill plan
- **THEN** the source of its six plain MXFP8 GEMMs is byte-identical in both

### Requirement: The draft head has its own kernels and no decode stage reads them

A plan with a draft head SHALL generate `gemv_lm_head_draft` and `gemv_lm_head_draft_m<M>` for each planned width, from
the dense NVFP4 GEMV's template and with its arguments. Adding them SHALL NOT change the source of any other kernel. No
kernel that decides an emitted token SHALL read the copy: the decode program SHALL bind `gemv_lm_head` with the option
as without it.

#### Scenario: Flash Next manifest
- **WHEN** Flash Next is generated with `--draft-head --verify-rows 2,8`
- **THEN** the manifest adds exactly `gemv_lm_head_draft`, `gemv_lm_head_draft_m2` and `gemv_lm_head_draft_m8`, all
  `generated`, to the manifest made with `--verify-rows 2,8` alone

#### Scenario: Decode does not use the copy
- **WHEN** the decode program is built from a plan with a draft head
- **THEN** no command launches a `gemv_lm_head_draft` kernel or binds one of the copy's buffers

### Requirement: A stationary down block reads its activations once per N group

Where the plan makes `down` stationary, a `gemm_moe_down_fp4` block (both modes) SHALL read each of its rows' activations from global memory once per launch, whatever the number of N-tiles in the group. Its results SHALL meet the same tolerances and bounds as the streaming form's, and blocks whose 64 rows lie past the end of a ragged M-tile SHALL exit without writing.

#### Scenario: Flash Next's source
- **WHEN** Flash Next's source is generated
- **THEN** the copies of the rows' activations come before the walk over the group's N-tiles, and the walk loads only weights and their scales

#### Scenario: Ragged M-tile
- **WHEN** an expert has 37 rows in a 128-row M-tile
- **THEN** the first block writes 37 rows' outputs, and the second writes nothing

#### Scenario: Inkling's source
- **WHEN** Inkling 2 mini's source is generated
- **THEN** its `down` gathers its rows for each k-block, one N-tile a block

### Requirement: The default mixer down kernel applies the norm factor after the product

In a plan with the one pass, `hc_prefill_combine_down` and its two other forms SHALL replace `hc_prefill_combine` and `hc_prefill_down`. They SHALL write the same norm factors as the combine and, unless the next mixer makes them again, the same combined state. They SHALL multiply `bf16(c + c w)` by the down rows, `c` the combined stream and `w` the norm weight, and scale each stream's sum by that stream's factor. Every other rounding point SHALL be the down kernel's.

#### Scenario: Source of the default
- **WHEN** Flash Next's source is generated without an option
- **THEN** it has the three forms of the one pass, the up kernels and the unpack or repack kernel that its storage needs, and neither the combine nor the down kernel

#### Scenario: Two runs
- **WHEN** the same chunk runs twice through the one pass
- **THEN** the outputs are bitwise equal

### Requirement: The draft head's kernels can overlap the kernel before them

Every `gemv_lm_head_draft` kernel SHALL wait for the kernel launched before it and SHALL load no activation ahead of that
wait, so a draft pass may launch the two overlapped. The source of every other NVFP4 GEMV SHALL NOT change.

#### Scenario: Overlapped launch
- **WHEN** Flash Next is generated with `--draft-head` and widths 2 to 7
- **THEN** all seven `gemv_lm_head_draft` kernels are listed among the kernels that wait, and their activations are neither
  `__restrict__` nor read with `__ldg`

### Requirement: Drafter kernels load nothing the pass writes before they wait

Every drafter kernel of a round SHALL wait for the kernel launched before it. A parameter that an earlier kernel or the
engine writes SHALL NOT be declared `__restrict__` for reading, since the compiler may then move its load above the wait.
Weights MAY be.

#### Scenario: Generated signatures
- **WHEN** the Flash Next drafter's module is generated
- **THEN** the only `const T* __restrict__` parameters of its waiting kernels are weights

### Requirement: The MTP input fusion is generated

For a model with an MTP layer, codegen SHALL generate the MTP input: a Gemma RMSNorm of the token's embedding and one
Gemma RMSNorm over all residual streams of the target's hidden state, then `fc_embedding` on the first and
`fc_hidden` on each stream with shared weights, the embedding projection added to every stream. Both projections stay
BF16.

#### Scenario: Flash Next MTP input
- **WHEN** codegen runs for `configs/qwen3.8-flash-next-nvfp4.json`
- **THEN** it generates the MTP input kernels with one norm over 4 x 2,560 values and 2,560 x 2,560 BF16 projections

### Requirement: PLE rows are hashed on the device

For a model with n-gram PLE, codegen SHALL generate a kernel that computes each n-gram head's table row from the device
token history with the same hash as the host: multiply-xor of the current and preceding tokens by the layer
multipliers, past tokens stopping at the previous EOS and padded with EOS. It SHALL copy those rows from the resident
table into the gather's input.

#### Scenario: Hash across an EOS
- **WHEN** the token history before position p holds an EOS two tokens back
- **THEN** the device rows for position p equal the host `PleHash` rows for the same history, with EOS in place of tokens before it

### Requirement: Acceptance runs on the device

Codegen SHALL generate an accept kernel that reads each verify row's draft and the target's per-row result, applies
the greedy or sampled acceptance rule, writes the emitted tokens and their count to a result slot, and advances the
committed position, token history, remaining budget and RNG offset. Random numbers SHALL come from the same Philox
stream as plain sampling, keyed by the seed and offset.

#### Scenario: All drafts accepted at temperature 0
- **WHEN** all four drafts equal the target's argmax at their rows
- **THEN** the accept kernel writes five tokens, the four drafts and row 4's argmax, and advances the position by five

### Requirement: The accepted row's state is selected on the device

Codegen SHALL generate a kernel that copies the conv and PLE histories of the row the accept kernel chose to where the
next round reads them, and the number of verify rows kept to the count the next round's GDN recurrence applies, with the
row index read from device memory, so a captured graph resumes from it.

#### Scenario: One draft accepted
- **WHEN** the accept kernel records that one draft was accepted
- **THEN** the select kernel copies the histories written after verify row 1 to the next round's input and sets the count to 2

### Requirement: Verify rows read their own position

Each per-row launch in a verify pass SHALL read its position from a per-row header that holds the committed position
plus the row index, written on the device before the pass, so the captured graph needs no host update.

#### Scenario: Row positions after an accept
- **WHEN** a round leaves the committed position at 140
- **THEN** the next verify pass's rows read positions 140 to 144

### Requirement: The fused MoE layer takes the shared expert's format

Codegen SHALL generate the fused MoE layer (F9, at M = 1 and at each verify width) for a BF16 shared expert as well as
an MXFP8 one, the routed experts unchanged. The MXFP8 source SHALL stay byte-identical to the source before this change.

#### Scenario: Flash Next MTP layer
- **WHEN** codegen runs for `configs/qwen3.8-flash-next-nvfp4.json` with the MTP layer planned
- **THEN** it generates F9 kernels whose shared expert reads 640 x 2,560 BF16 rows, beside the main layers' unchanged MXFP8 F9 kernels

### Requirement: The MTP prefill's GEMMs are generated

For a plan with an MTP layer whose input projections and stacked attention input are BF16, and whose target has mixer and
sparse-attention prefill plans, codegen SHALL generate one hidden x hidden GEMM for both input projections, sized for a
block's streams, and one for the attention input, sized for a block's positions. A plan without an MTP layer SHALL
generate neither, and its source SHALL not change.

#### Scenario: Flash Next with four drafts
- **WHEN** codegen runs for `configs/qwen3.8-flash-next-nvfp4.json` with four drafts planned
- **THEN** it generates `gemm_mtp_fc` for 8,192 rows of 2,560 x 2,560 and `gemm_mtp_qsa_in_proj` for 2,048 rows of 13,952 x 2,560

### Requirement: The MTP prefill's mixer rounds as decode does

When the target's prompt mixer is the one-pass kernel, a plan with the MTP prefill's blocks SHALL also generate the exact
combine and down kernels, and the blocks SHALL run those. The target's prompt SHALL keep the one-pass kernel. `verify`
SHALL check both mixers.

#### Scenario: One-pass target with four drafts
- **WHEN** codegen runs for a plan whose target has the one-pass mixer and whose MTP layer has blocks
- **THEN** the manifest holds `hc_prefill_combine_down`, `hc_prefill_combine` and `hc_prefill_down`
- **AND** without an MTP layer it holds only the first

### Requirement: The width-M GDN recurrence runs a pass's tokens in one launch

`gdn_recurrence_m<M>` SHALL run M tokens in order over one GDN layer, each as `gdn_recurrence` does from the state the token before it left,
and SHALL write each token's output row. It SHALL read and write the layer's FP32 state once per launch.

#### Scenario: Five tokens in one launch
- **WHEN** a width-5 launch runs from state S with no logged update to apply
- **THEN** its five output rows equal bitwise those of five chained `gdn_recurrence` launches from S, and the stored state is still S

### Requirement: The width-M GDN recurrence folds the accepted tokens of the pass before

`gdn_recurrence_m<M>` SHALL first apply the first `accepted` token updates in the layer's log to the state and store the result, where `accepted` is a count from
0 to 8 read from device memory. It SHALL then run its M tokens from that state and replace the log's first M entries. The log's layout SHALL NOT depend on M.

#### Scenario: Three of five tokens accepted
- **WHEN** a width-5 launch runs from state S with `accepted` 0, and a second width-5 launch runs with `accepted` 3
- **THEN** the state the second launch stores equals bitwise the state the third of five chained `gdn_recurrence` launches from S left

#### Scenario: Rounds of different widths
- **WHEN** a width-3 launch follows a width-8 launch of which seven tokens were accepted
- **THEN** the state it stores equals bitwise the state seven chained `gdn_recurrence` launches left

### Requirement: The logged recurrence updates can be applied alone

A plan with verify widths and a GDN layer SHALL generate `gdn_state_fold`, which applies the first `accepted` token updates of a layer's log to its state
in place, with the bits `gdn_recurrence_m<M>` gives that state, and changes nothing else.

#### Scenario: Leaving speculation
- **WHEN** `gdn_state_fold` runs with `accepted` 2 after a width-5 launch from state S
- **THEN** the state equals bitwise the one two chained `gdn_recurrence` launches from S left, and `gdn_recurrence` can continue from it

### Requirement: An MXFP8 width variant keeps extreme rows exact

An MXFP8 width variant, and the shared expert of the width-M MoE layer, SHALL give the M = 1 bits also for rows whose sums leave the range that f32
holds, whatever the other rows of the launch contain.

#### Scenario: One extreme row
- **WHEN** a width-5 projection runs with one activation row large enough that the M = 1 kernel sums it in f64, beside four ordinary rows
- **THEN** all five output rows equal their M = 1 outputs bitwise

### Requirement: Waiting kernels read step data as ordinary memory

A kernel in `Generated.pdl` SHALL NOT declare a buffer that a kernel of the step or round writes as `const T* __restrict__`, and SHALL NOT read one with `__ldg`, directly or through a helper. Both promise that the data is constant while the kernel runs. Weights, and tables written before the graph is launched, MAY use both.

#### Scenario: Declarations in every launch list
- **WHEN** Flash Next's decode, verify, state-select, speculation and MTP prefill launches are bound, in either BF16 storage
- **THEN** no waiting launch passes a buffer the step writes to a `const T* __restrict__` parameter

#### Scenario: Explicit constant loads
- **WHEN** the source of any config's waiting kernels and their helpers is read
- **THEN** every `__ldg` loads through a weight, scale or weight-table pointer

#### Scenario: A declaration put back
- **WHEN** `gdn_recurrence` declares its input `const bf16* __restrict__` again
- **THEN** the check names that kernel and parameter

### Requirement: Prefill stages write MXFP8 where an MXFP8 GEMM reads their output

Codegen SHALL generate a form of `gdn_prefill`, `hc_prefill_up` and `qsa_prefill_attention` that writes its output in MXFP8: `gdn_prefill_mx8`, `hc_prefill_up_mx8` and `qsa_prefill_attention_mx8`. Each SHALL write the values and scales that `quant_mx8_rows` makes of the BF16 form's output, byte for byte, and SHALL leave everything else it writes with the BF16 form's bits. Nothing past the chunk's last token MAY be written.

#### Scenario: Ragged token count
- **WHEN** each form runs on the same inputs as its BF16 form for 100 tokens
- **THEN** its values and scales are byte-identical to the quantizer's of the BF16 output, and the rows from 100 on keep their bytes

#### Scenario: Recurrent state
- **WHEN** `gdn_prefill_mx8` and `gdn_prefill` run on the same chunk
- **THEN** both leave the same bits in the recurrent state and in the convolution state

#### Scenario: NaN in the value cache
- **WHEN** a selected position's V holds a NaN byte
- **THEN** `qsa_prefill_attention_mx8` writes what the quantizer makes of the BF16 form's output, NaN included

### Requirement: The BF16 forms do not depend on the MXFP8 ones

The source of `gdn_prefill`, `hc_prefill_up` and `qsa_prefill_attention` SHALL be the same with and without their MXFP8 forms, and each MXFP8 form SHALL differ from its BF16 form only in its last step, which stores the output.

#### Scenario: Flash Next
- **WHEN** Flash Next is generated
- **THEN** the three BF16 kernels' source is byte-identical to that from before the MXFP8 forms existed

### Requirement: A prompt chunk launches no separate quantizer

A prompt chunk SHALL hand each MXFP8 GEMM of its GDN and QSA stages the rows that the stage's kernel before it wrote in MXFP8, and its MoE stages SHALL launch neither `quant_mx8_rows` nor `quant_fp4_rows`. A call that asks a mixer for MXFP8 rows under a plan without that form SHALL fail before any launch.

#### Scenario: Projections read what was written
- **WHEN** a chunk of Flash Next is bound
- **THEN** `gemm_gdn_in_proj` and `gemm_qsa_in_proj` read the attention mixer's two output buffers, and `gemm_gdn_out_proj` and `gemm_qsa_o_proj` those of their layer's kernel

#### Scenario: No form planned
- **WHEN** a model's attention and recurrent projections are BF16 and a mixer call asks for an MXFP8 output
- **THEN** the call fails before any launch and says that the plan has no kernel for it

### Requirement: One quantizer writes both formats of a MoE layer's x

`quant_mx8_fp4_rows_gate` SHALL read x once and write the bytes that `quant_mx8_rows` and `quant_fp4_rows` make of it, the latter at the routed experts' gate/up `input_scale`.

#### Scenario: Edge values
- **WHEN** x holds zeros, subnormals, values at both ends of the BF16 range and random finite bit patterns, for a token count that is not a multiple of 8
- **THEN** both outputs equal the separate quantizers' byte for byte, and nothing past the last token is written

### Requirement: The round's kernels do not need an MTP layer

A plan for a block drafter with k drafts SHALL generate the row positions, accept, state select and device PLE row
kernels for k drafts, k from 1 to 7, and none of the MTP layer's. A plan with `--mtp` SHALL generate the source it did
before.

#### Scenario: Seven drafts
- **WHEN** Flash Next is planned for a block drafter with 7 drafts
- **THEN** `accept_greedy`, `accept_sampled`, `state_select`, `verify_row_positions` and `ple_ngram_rows` are generated for 8 rows, and no kernel's name starts with `mtp_` or `gemv_mtp_`

### Requirement: Mixer prefill kernels take streams in rows or in tiles

`hc_prefill_combine_down` SHALL read its streams, and write the combined ones, each in rows `[token][stream][column]` or in tiles `[token / 128][stream][column / 32][token % 128][column % 32]`, as its caller says for each buffer. `hc_prefill_up` and `hc_prefill_up_mx8` SHALL read either. The layout SHALL NOT change any output value's bits. Rows of a tile past the chunk's last token SHALL NOT be written. The exact combine and down kernels SHALL take rows only.

#### Scenario: Tiles in and out
- **WHEN** the same 16,384 tokens go through a mixer in rows and in tiles
- **THEN** the combined streams, factors, activated rows, injections and output hold the same bits for every token

#### Scenario: Chunk of 100 tokens in tiles
- **WHEN** a tiled chunk ends inside a 128-token tile
- **THEN** the places of tokens 100 to 127 keep their values

### Requirement: The one pass reads down weights in the order of its steps

`hc_prefill_combine_down` SHALL read the down and injection weights from one buffer ordered `[stream][column / 32][row][column % 32]`, the injection rows after the down rows. With 12-bit storage `hc_prefill_unpack` SHALL write that order. With BF16 storage `hc_prefill_repack` SHALL copy the checkpoint's rows into it, and SHALL be generated only for a plan with the one pass and BF16 down weights.

#### Scenario: Two storages
- **WHEN** the same weights are stored in 12 bits and in BF16
- **THEN** the unpack and the repack kernel leave the same bits in the buffer

#### Scenario: Exact kernels
- **WHEN** a plan has only the exact kernels
- **THEN** the unpack kernel writes whole rows, and no repack kernel is generated

### Requirement: Mixer calls check the stream and weight layouts

The host calls SHALL refuse, before any launch, a tiled buffer that does not hold whole 128-token tiles, a tiled buffer given to the exact kernels, and a one-pass mixer without the buffer for step-ordered weights.

#### Scenario: Room for 100 rows only
- **WHEN** a tiled state of 100 tokens has room for 100 rows
- **THEN** the call fails naming the state and the bytes that 128 rows need

### Requirement: A mixer can leave its streams to the next one

`hc_prefill_combine_down_skip` SHALL be the one pass without the store of the combined streams. The next mixer SHALL then take the streams that this one read and, as its held block output, the output that was pending here, if any. `hc_prefill_combine_down_two` SHALL add the held output and then the mixer's own, rounding to BF16 after each. Every output of both mixers SHALL have the bits that it has when both store their streams.

#### Scenario: Two mixers at 16K
- **WHEN** 16,384 tokens go through two mixers and the first has no place for its streams
- **THEN** both mixers' factors, activated rows, injections and outputs, and the second's combined streams, equal those of two mixers that both store them, bit for bit

#### Scenario: No pending output at the first mixer
- **WHEN** the first of the two mixers has no pending block output
- **THEN** the second adds only the first's output, and the bits are equal

### Requirement: The up kernels can add the pending block output

`hc_prefill_up` and `hc_prefill_up_mx8` SHALL take a pending block output that is not yet in the streams they read, and add it with the rounding of `hc_prefill_combine_down`. Without one they SHALL use the streams as they are.

#### Scenario: A mixer that stored no streams
- **WHEN** the up kernel of such a mixer reads the streams that its down kernel read, and the block output pending there
- **THEN** its output equals the one made from stored combined streams, bit for bit

### Requirement: Mixer calls check what a skipped store needs

The host calls SHALL refuse, before any launch, the exact kernels without a place for the combined streams or with a held block output, and a held block output without a pending one or without a place for the streams. A held output's buffers SHALL be checked for size, alignment and overlap as the pending output's are.

#### Scenario: Exact kernels without room for the streams
- **WHEN** a mixer call for the exact kernels names no buffer for the combined streams
- **THEN** the call fails and says that the exact kernels store them at every mixer
