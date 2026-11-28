## ADDED Requirements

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

## MODIFIED Requirements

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

### Requirement: Hybrid plans generate no kernels until their op classes exist

For a hybrid plan, code generation SHALL emit source only for op classes whose kernel exists: the
NVFP4 decode GEMVs that tile and the MXFP8 decode GEMVs. Every other op class SHALL be listed as
`planned` with no source, because the dense kernels assume full-head RoPE, dense attention and
uniform weights. Its cache key SHALL include the plan, so two hybrid plans never share an output
directory.

#### Scenario: Flash Next emit
- **WHEN** `sparkforge emit configs/qwen3.8-flash-next-nvfp4.json` runs
- **THEN** `gemv_gdn_in_proj`, `gemv_gdn_out_proj`, `gemv_qsa_in_proj`, `gemv_qsa_o_proj`, `gemv_expert_gate_up`, `gemv_expert_down`, `gemv_shared_gate_up` and `gemv_shared_down` are `generated`, every other op class is `planned`, and the source contains exactly those eight `__global__` functions

#### Scenario: Hybrid without NVFP4 experts
- **WHEN** a hybrid config maps its routed experts to MXFP8 and every other module to BF16
- **THEN** every op class is `planned` and the source contains no `__global__` function
