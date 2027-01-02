# gpu-verification Specification

## Purpose

`sparkforge verify [--bench]` (`src/verify.rs`) is the definition of "a kernel works": it runs every
generated kernel on a GB10 against an f64 CPU reference and can time it. CI has no GPU, so this is
run by hand on a Spark and its results are recorded in the pull request.

## Requirements

### Requirement: Kernels are compared to an f64 reference with a fixed tolerance

Inputs SHALL be bf16 values drawn uniformly from [-1, 1) by a seeded xorshift generator (default
seed 0x5eed). The reference SHALL be computed in f64 from the same bf16 inputs. The per-element
error SHALL be |gpu - ref| / (|ref| + 0.01 * max|ref|); a NaN or infinite GPU value SHALL count as
infinite error. A check passes when the worst element is below 1/64, and the command MUST exit
non-zero if any check fails.

#### Scenario: Current kernels pass
- **WHEN** `verify` runs on a GB10 for Llama 3.1 8B and for Qwen3-30B-A3B in BF16
- **THEN** every check passes with worst per-kernel error at most 3.9e-3 (measured 3.82e-3, from `rope_kv_append` at position 4095 and `residual_add`)

### Requirement: Each generated kernel is exercised where it is most likely to break

Verification SHALL check: `rmsnorm` on 4 rows; `rope_kv_append` at positions 1, 4095, 32767 and
`max_position_embeddings - 1` (those below the maximum); decode attention at sequence lengths 1, 37,
1000 and the planned context; `silu_mul`; `residual_add`; `embed_gather` (bitwise rows);
`argmax_advance` (planted ties and NaNs, the recorded token and the advanced position); and every
generated GEMV. Kernels whose status is `planned` SHALL be listed as skipped rather than silently
omitted.

#### Scenario: NVFP4 plan
- **WHEN** `verify` runs for Qwen3-30B-A3B with NVFP4 weights
- **THEN** the four NVFP4 GEMVs are checked, and no GEMV appears in the "not generated yet (skipped)" list

#### Scenario: Flash Next plan
- **WHEN** `verify` runs for `configs/qwen3.8-flash-next-nvfp4.json`
- **THEN** `gemv_expert_gate_up` and `gemv_expert_down` are checked with 10 slots each, the six MXFP8 GEMVs, the MoE kernels, the QSA indexer kernels, the three HyperConnection kernels and the two Gated DeltaNet kernels are checked, and every other op class is listed as skipped

### Requirement: Timings measure DRAM, not L2

With `--bench`, each GEMV SHALL be timed rotating through weight copies of at least 3x the 24 MB L2; GB/s SHALL be weight bytes over kernel time. Attention SHALL be timed at the planned context. The report SHALL include a per-token estimate of isolated kernel times per layer (per active expert, once for a grouped GEMV, or a timed `moe layer` for the layer's MoE) plus `lm_head`, omitted when a required kernel wasn't generated.

#### Scenario: BF16 GEMV bandwidth
- **WHEN** `verify --bench` runs for Llama 3.1 8B on a GB10
- **THEN** `gemv_lm_head` (1.05 GB of weights) reports about 245-251 GB/s

#### Scenario: NVFP4 per-token estimate
- **WHEN** `verify --bench` runs for Qwen3-30B-A3B with NVFP4 weights on a GB10
- **THEN** the report includes a per-token estimate that counts `gemv_expert_gate_up` and `gemv_expert_down` once per layer

#### Scenario: Shared expert without a fitting activation kernel
- **WHEN** a MoE plan's shared expert is 4096 wide while `silu_mul` is generated at the routed width of 768
- **THEN** the report omits the per-token estimate even when both shared GEMVs were timed

#### Scenario: Fused MoE layer
- **WHEN** `verify --bench` runs for Qwen3-30B-A3B in BF16 on spark-5
- **THEN** the estimate uses the 322.2 µs layer (40.64 ms, 24.6 tok/s at 32K) and also prints 42.99 ms (23.3 tok/s) from the per-expert kernels

### Requirement: Verification refuses a model with no generated kernels

`sparkforge verify` MUST fail with a message naming the model when its plan generates no kernels,
rather than reporting an empty pass, and MUST do so before creating a CUDA context.

#### Scenario: Flash Next verify
- **WHEN** the refusal check is given a Flash Next manifest whose entries are all `planned` (every valid hybrid config now generates its HyperConnection kernels)
- **THEN** it fails stating that no kernels are generated for this model yet

#### Scenario: Host without a GPU
- **WHEN** the same command runs on a host where CUDA cannot initialize
- **THEN** it reports the same planned-only error instead of a CUDA failure

### Requirement: NVFP4 inputs are checkpoint-format bytes checked against an independent reference

NVFP4 GEMV inputs SHALL be drawn as checkpoint-format bytes: E2M1 code bytes, E4M3 scale bytes and f32 global scales from the seeded generator. The weight loader's repack SHALL turn them into the GPU operands. The f64 reference SHALL dequantize the checkpoint-format bytes, never the repacked ones, and the same 1/64 tolerance SHALL apply.

#### Scenario: NVFP4 kernels pass
- **WHEN** `verify` runs on a GB10 for Qwen3-30B-A3B with NVFP4 weights and for `configs/qwen3.8-flash-next-nvfp4.json`
- **THEN** every NVFP4 GEMV check passes below 1/64

### Requirement: NVFP4 checks cover scale edge cases, fused segments and expert order

Each NVFP4 GEMV check SHALL include scale bytes 0x00, 0x01 and 0x07 and a distinct global scale per fused segment. A grouped check SHALL use distinct expert ids that are neither contiguous nor sorted.

#### Scenario: Wrong segment scale
- **WHEN** a kernel applied the gate global scale to the up rows
- **THEN** the up rows' error exceeds 1/64, because the check's gate and up scales differ by a factor of 2

#### Scenario: Activation at the BF16 limit
- **WHEN** one row has code +6 with scale byte 0x01 at the only K position whose activation is nonzero, the largest finite BF16
- **THEN** that row's output is finite and within 1/64 of the reference, about 4e36 times its global scale

#### Scenario: Activation at the BF16 limit under a small global scale
- **WHEN** a row has code +6 with block scale 1.0 and global scale 1/8 at the only K position whose activation is nonzero, the largest finite BF16
- **THEN** that row's output is finite and within 1/64 of the reference, about 2.54e38

### Requirement: Split-K NVFP4 GEMVs are checked for bitwise replay

A split-K NVFP4 GEMV SHALL run on 4 activation vectors in turn, each checked against its own reference, on one workspace whose counters are never cleared. After 63 more launches, the first vector SHALL run again over a NaN-sentinel output, and the check SHALL fail unless that output is bitwise identical to its first.

#### Scenario: Stale counter
- **WHEN** a split-K GEMV's last-arriving split fails to reset its counter
- **THEN** no split writes the second launch's output, the NaN sentinel remains, and the check fails

### Requirement: Grouped NVFP4 GEMVs are timed without L2 reuse

With `--bench`, a grouped NVFP4 GEMV SHALL be timed over copies of the whole expert table, each launch reading distinct expert ids, with enough copies that the launches between two reads of one expert copy read at least 3 x L2 bytes. The GB/s of any NVFP4 GEMV SHALL count the weight and scale bytes it reads: for a grouped GEMV, those of the active experts.

#### Scenario: Flash Next gate/up bandwidth
- **WHEN** `verify --bench` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** `gemv_expert_gate_up` reports GB/s over 10 x 1,843,200 bytes per launch from one copy of all 512 experts, with no expert reread within 3 x L2 bytes

#### Scenario: Small expert table
- **WHEN** a grouped GEMV has 8 experts of 1,990,656 bytes and 2 slots
- **THEN** the timing allocates 5 copies of the table and reads each expert copy again only after 19 other launches (75.6 MB)

#### Scenario: Batches that do not divide the table
- **WHEN** a grouped GEMV has 10 experts of 18,874,368 bytes and 6 slots
- **THEN** the timing allocates 2 copies of the table, and no expert is read by two consecutive launches

### Requirement: A dense decode step matches the CPU reference at every layer boundary

For a dense BF16 model, `verify` SHALL run a decode step of 2 layers of random weights wired from
the generated kernels against the CPU reference, and compare the hidden state after each layer's
attention and MLP residual adds, and the logits. The same steps replayed from a captured CUDA Graph
SHALL give bitwise the same logits. Any other model SHALL print why the check was skipped.

#### Scenario: Llama 3.1 8B
- **WHEN** `verify` runs for Llama 3.1 8B on a GB10
- **THEN** four steps from an empty cache and two steps after a random 1000-position prefix pass at every boundary, one row per layer boundary and case (measured 7.2e-4 to 6.4e-3), and the graph replay matches bitwise with the argmax recorded as the next token

#### Scenario: Mixture-of-experts model
- **WHEN** `verify` runs for Qwen3-30B-A3B
- **THEN** it prints that the decode step check was skipped because mixture-of-experts layers are not covered

### Requirement: Layer boundaries are measured against the tensor's scale

The decode-step error SHALL be max|gpu - ref| / max|ref| over the tensor, with the 1/64 tolerance.
Both sides round every op to bf16, so a residual add that cancels to near zero makes the
per-element error meaningless there.

#### Scenario: Correct step under the per-element metric
- **WHEN** the same Llama 3.1 8B step is measured per element instead
- **THEN** it would fail (measured 4.4e-2 at layer 0 to 4.2e-1 at the logits), which is why the scaled metric is used

#### Scenario: Wiring bug
- **WHEN** the step omits the newest token from attention, feeds `o_proj` the wrong buffer, or drops the MLP residual add
- **THEN** the check fails (measured 0.6 to 3.9)

### Requirement: The CPU reference rounds where HF transformers does in bf16

The reference (`src/reference.rs`) SHALL compute each op in f64 and round its output once to bf16
(round to nearest even, not through f32) wherever the GPU stores bf16: RMSNorm rounds `x * rsqrt(mean(x^2) + eps)` before the weight
multiply (as HF's `LlamaRMSNorm` does) and again after it; each GEMV, the RoPE output, the attention
output, SiLU-and-multiply and the residual sum are rounded; attention probabilities are not; the
logits are compared unrounded.

#### Scenario: RMSNorm rounding
- **WHEN** the reference normalizes 4096 random elements
- **THEN** each output equals bf16(w * bf16(x * r)), and some differ from rounding x * r * w once

#### Scenario: Rounding through f32 would tie the wrong way
- **WHEN** an f64 result is 1 + 2^-8 + 2^-25, just above a bf16 midpoint that f32 rounds onto
- **THEN** the reference gives 1 + 2^-7, where going through f32 gives 1

### Requirement: Decoded logits match the CPU reference on real weights

`generate --check N` SHALL compare the prefill's logits, then the next N - 1 steps', with the CPU reference. The reference streams the checkpoint and runs the whole prompt first. It SHALL use the scaled metric and the 1/64 tolerance and fail if any step exceeds it. The reference SHALL refuse a model whose shapes differ from the checkpoint's binding, and a failed step SHALL restore every cache slot it wrote.

#### Scenario: Llama 3.1 8B
- **WHEN** Llama 3.1 8B is checked at 4 positions on a GB10 after a 20-token prefill
- **THEN** every position passes (8.5e-3 at the prefill, 5.4e-3 to 6.9e-3 after it) and the greedy token equals the reference's argmax in 4 of 4

### Requirement: Prefill GEMMs are checked at the planned and a ragged length

`verify` SHALL check every generated prefill GEMM against an f64 reference at the planned M and at 37 rows fewer through `prefill::gemm`, and at half the planned M with the manifest's grid, on 8 sampled rows across all columns and every row of 16 sampled columns. It SHALL fail the GEMM if a row past M is written, if one misaligned row of A isn't refused by the alignment check, or if a copy on another stream completes while the largest GEMM is held at a host gate.

#### Scenario: Both example models
- **WHEN** `verify` runs for Llama 3.1 8B and Qwen3-30B-A3B in BF16 on a GB10
- **THEN** every generated GEMM passes, with worst error 3.83e-3

#### Scenario: Planned M of 1
- **WHEN** `verify --prefill-tokens 1` runs for Llama 3.1 8B
- **THEN** the misaligned probe of one row is refused by the A alignment check and every GEMM passes

#### Scenario: Untracked launch
- **WHEN** `prefill::gemm` launches with raw addresses instead of its views, at the planned M or at 1 row
- **THEN** the second-stream copy reads stale output and `verify` fails

### Requirement: Prefill GEMMs report TFLOP/s and a prompt estimate

With `--bench`, `verify` SHALL time each generated prefill GEMM at the planned M and report TFLOP/s. It SHALL print a prefill estimate for the planned prompt: the layers' GEMMs (shared experts included) and `attn_prefill`, plus one `gemv_lm_head`, stating that norms, RoPE and activations are not included. Otherwise it SHALL name the kernel whose timing is missing.

#### Scenario: Llama 3.1 8B on GB10
- **WHEN** `verify --bench` runs for Llama 3.1 8B on spark-5
- **THEN** the GEMMs run at 65.6 to 75.1 TFLOP/s and the estimate is about 417 ms for 2048 tokens (about 4,900 tok/s)

#### Scenario: Qwen3-30B-A3B on GB10
- **WHEN** `verify --bench` runs for Qwen3-30B-A3B in BF16
- **THEN** the dense GEMMs run at 68 to 69 TFLOP/s and the M = 128 expert shapes at 25 to 33

### Requirement: Prefill attention matches f64 causal attention

`verify` SHALL check `attn_prefill` against f64 causal attention at 1, 128, the planned length, 2048 and 8192 rows from position 0, and 128 rows from position 1000, on all rows up to 256, else sampled rows. The error SHALL be scaled by the largest output. Rewriting the cache past a row SHALL leave it bitwise unchanged, as SHALL NaN in V (or K and V) past it. A row attending a V value that isn't finite SHALL be NaN there, alone or after an earlier row, even at a weight of 0.

#### Scenario: Both example models on GB10
- **WHEN** `verify --bench` runs for Llama 3.1 8B and Qwen3-30B-A3B
- **THEN** every case passes (worst 3.68e-3), causality, the NaN and the infinity cases hold, and attention with its `v_nonfinite` pass runs at 68.4 to 69.1 TFLOP/s at 2048 rows and 79.6 to 82.1 at 8192

#### Scenario: Mutations are caught
- **WHEN** the kernel attends one future key, skips a tile a row needs, drops the O rescale, or ignores the `v_nonfinite` flag
- **THEN** `verify` fails

### Requirement: Prefill matches token-by-token decode

`verify` SHALL prefill a 100-token prompt on two layers of random weights, in one chunk and in chunks of 48, and compare with decode steps over the same tokens. Every layer's KV cache and the last logits SHALL agree within the scaled tolerance. The greedy token SHALL be their argmax, and the captured graph SHALL decode on from the prefill as a plain step does. Both chunkings SHALL give bitwise the same logits.

#### Scenario: Llama 3.1 8B shapes on GB10
- **WHEN** `verify` runs for Llama 3.1 8B
- **THEN** the KV caches agree within 7.25e-3, the logits within 7.53e-3, and the handoff and chunking checks pass

#### Scenario: RoPE row position dropped
- **WHEN** `rope_kv_append` ignores the row and rotates every prompt row at the chunk's first position
- **THEN** the KV cache, logits and handoff checks fail

### Requirement: A planned prefill kernel missing from the manifest fails verification

`verify` SHALL fail, naming the kernel, when the plan schedules a prefill GEMM with no manifest entry, or has prefill attention without a generated `attn_prefill` and `v_nonfinite` (`codegen::missing_prefill_kernels`). An entry that is present but planned SHALL stay an honest skip. The prefill step check SHALL fail when `PrefillKernels` refuses a dense plan's bundle for any other reason.

#### Scenario: Entry removed
- **WHEN** `attn_prefill` and `gemm_o_proj` are removed from a Llama 3.1 8B manifest
- **THEN** both are named as missing, while a W4A16 plan's planned GEMMs and a hybrid plan report none

### Requirement: The CPU reference reads with the step's model

`CheckpointWeights::check` SHALL require the model its reads index with to have the step model's hidden width, MLP width, layers, heads, KV heads, head dimension and vocabulary, before any tensor shape check or read.

#### Scenario: Narrower read model
- **WHEN** the step's model is 16 wide and the reference's read model 8 wide over the same checkpoint
- **THEN** the step is refused before the first read and the cache is unchanged

### Requirement: The MoE prefill estimate counts only the experts a prompt can reach

The prefill estimate SHALL charge min(experts, tokens × `experts_per_tok`) routed-expert GEMM pairs per layer.

#### Scenario: One-token Qwen3-30B-A3B prompt
- **WHEN** the estimate is made for a plan with 1 prompt token
- **THEN** it charges 8 expert pairs per layer, not 128, and 2048 tokens still charge all 128

### Requirement: MXFP8 GEMVs are checked against an independent reference

Each generated MXFP8 GEMV SHALL be checked on checkpoint-format bytes: E4M3 weights uniform over the non-NaN values and UE8M0 scales over 2^-6 to 2^1, including the scale bytes 0x00 and 0x01 (in a second launch when there is only one scale byte), against an f64 reference that decodes both with decoders of its own.

#### Scenario: Flash Next MXFP8 GEMVs
- **WHEN** `verify` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** `gemv_gdn_in_proj`, `gemv_gdn_out_proj`, `gemv_qsa_in_proj`, `gemv_qsa_o_proj`, `gemv_shared_gate_up` and `gemv_shared_down` pass below 1/64

#### Scenario: One scale byte
- **WHEN** an MXFP8 GEMV has N = 1 and K = 32
- **THEN** both edge scales are checked, in two launches

### Requirement: MXFP8 GEMVs are probed at the edges of the f32 range

Each generated MXFP8 GEMV SHALL be probed on row 0 with activations zero except where a probe sets them: every scenario of kernel-codegen "MXFP8 block scales are applied where f32 cannot overflow or flush early" that fits its K, and weight 1 with scale byte 0x01 against 3.39e38 (3.984375). A probe SHALL rewrite only row 0 in place, so it costs O(K) host memory. Outputs SHALL equal the reference exactly where BF16 represents it, and be within 1/256 otherwise.

#### Scenario: Flash Next probes
- **WHEN** `verify` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** every MXFP8 GEMV reports all twelve probes ok (every shape has K of at least 640)

#### Scenario: One scale block
- **WHEN** an MXFP8 GEMV has N = 1 and K = 32
- **THEN** the eleven probes that fit one scale block run on row 0

### Requirement: MXFP8 GEMVs are timed over at least eight weight copies

With `--bench`, an MXFP8 GEMV SHALL rotate through max(8, ceil(3 x L2 / bytes)) weight copies, at most 1,024, where bytes counts weights and scales, with scale bytes 121 to 128 repeating so every warp step reads scales on both sides of 1, and SHALL report GB/s over those bytes.

#### Scenario: Fused GDN projection
- **WHEN** `verify --bench` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** `gemv_gdn_in_proj` (43.5 MB) rotates 8 copies and reports at least 225 GB/s

#### Scenario: Launch-bound GEMV
- **WHEN** an MXFP8 GEMV is too small for 1,024 copies to reach 3 x L2 (N = 1, K = 32, for example)
- **THEN** it rotates 1,024 copies, and its row says it is L2-resident and launch-bound, not a DRAM figure

### Requirement: The QSA indexer is checked against the reference, the selection exactly

For a plan with `qsa_indexer`, `verify` SHALL compare `qsa_index_prep` with the CPU reference over up to two groups at each end of the cache, one cancelling. At contexts 1, 5, 2,051, 32,768 and the maximum it SHALL check `qsa_index_select`'s scores against f64 and its selection exactly against the reference selection of its scores, with a top tie and a partly selected cutoff tie placed by the GPU's scores, the counter 0 after each launch and after timing, and output over a sentinel.

#### Scenario: Flash Next on GB10
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --bench` runs on spark-5
- **THEN** prep matches (queries and keys error 0, the cancelling group exact) and every selection exact; select takes 4.1, 6.2, 12.8, 35.7 and 122.0 µs at contexts 1, 5, 2,051, 32K and 262K (up to 161 µs at 262K on other data, when the threshold search needs a second pass), and prep 6.1 µs

#### Scenario: Mutations are caught
- **WHEN** ties go to the higher id, the last CTA skips the counter reset only at context 1, only at the last context, or on a single timed launch, or the CPU reference pools in f64
- **THEN** `verify` fails; forcing the radix fallback keeps every selection exact

#### Scenario: Small caches
- **WHEN** Flash Next with 4, 8 or 12 maximum positions (1, 2 or 3 groups) is verified, with and without `--bench`
- **THEN** every prep window and the timed launch stay inside the cache, and every indexer row passes

### Requirement: The MoE router and layer are checked exactly and stage by stage

`verify` SHALL check `moe_router` with exact ties planted at the top-k boundary and the top, under both normalizations (the other compiled in a second engine): ids exactly equal to the reference ranking of the GPU's logits, weights and logits within tolerance, in two launches: x, then -x with the counter carried over. It SHALL run the whole MoE layer and compare each stage it writes to memory with f64 from the GPU's previous stage. `--bench` SHALL time the layer, router included.

#### Scenario: Both MoE models on GB10
- **WHEN** `verify --bench` runs for Qwen3-30B-A3B and Flash Next on spark-5
- **THEN** the router ids are exact; Qwen3-30B-A3B's 3-launch layer takes 322.2 µs and Flash Next's 3-launch F9 layer about 143 µs (main's 7-launch layer about 161 µs in the same session), every stage within 3.1e-3

#### Scenario: Mutations are caught
- **WHEN** ties go to the higher id, `moe_down` ignores the weights, `moe_gate_up` swaps gate and up, or `moe_combine` ignores the shared gate
- **THEN** `verify` fails

### Requirement: HyperConnection kernels are checked against GatedResidual

Each generated HyperConnection kernel SHALL be checked against an f64 reference of the fork's `GatedResidual` that rounds to BF16 where it does: the down kernel with and without a pending combine (combined state, normalized streams and down rows), and the up kernel from the reference's BF16 down outputs and normalized streams.

#### Scenario: Flash Next HyperConnection
- **WHEN** `verify` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** `gemv_hc_down_inject`, `gemv_hc_down_final` and `gemv_hc_up` pass below 1/64, and both down kernels report a bitwise identical replay

### Requirement: A HyperConnection mixer is timed against its budget

With `--bench`, each HyperConnection kernel SHALL be timed over max(8, ceil(3 x L2 / bytes)) rotated weight copies, and a whole mixer, `gemv_hc_down_inject` then `gemv_hc_up` back to back, SHALL be reported as `hc_mixer` together with its budget of 1.15 x weight bytes / 245 GB/s.

#### Scenario: Flash Next mixer
- **WHEN** `verify --bench` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** `hc_mixer` reports its time beside a budget of 61.9 µs

### Requirement: The F9 layer is checked per slot group, routed alone, and on repeat

For a `MixedFused` layer `verify` SHALL score the routed and shared activations separately and check the output twice: as run, and from a down launch with a zero gate in its own `sg` buffer (the routed sum alone, for any x). Counters SHALL be 0 after every launch, and a repeat launch over sentinels SHALL be bitwise equal. With `--bench`, the output SHALL be set to sentinels before timing; afterwards it SHALL match and the counters SHALL be 0.

#### Scenario: F9 mutations are caught
- **WHEN** either F9 kernel skips its counter reset, swaps gate and up (routed or shared), drops a split from its reduce, ignores the routing weights or the shared gate, or drops the shared rows
- **THEN** `verify` fails

#### Scenario: Low-energy input
- **WHEN** the layer's input is scaled by 1/256, so x · (-x) is too small to drive a sigmoid to 0
- **THEN** the routed-only check still passes on a correct layer

### Requirement: The F9 layer's tails are checked against f64

For a `MixedFused` layer `verify` SHALL run both F9 kernels on fixtures with stated sums. The routed fixtures SHALL hold one expert, read by every slot, on the device and on the host. The fixtures SHALL fit one 64-wide hidden tile. Each stated activation and output SHALL match f64: within 1/256 and nonzero for the SiLU tail, bitwise for the others, and every other output row 0.

#### Scenario: Stated fixtures
- **WHEN** `verify` runs a `MixedFused` layer
- **THEN** it checks silu(-96) × 2^20 in every slot and the shared expert, shared silu 2^-61 and 2^-71, 0.5 × 2^128 → BF16 2^127, the residuals 2^-26 and 2^-25, and a zero gate over an infinite shared row giving the routed sums

#### Scenario: Tail mutations are caught
- **WHEN** the routed epilogue's f64 redo is removed, the shared down row is stored as f32, the shared epilogue narrows its sums to f32, the combine adds in f32, or the combine multiplies a zero gate by the shared row
- **THEN** `verify` fails, naming the lost tail, range, operand, precision or zero gate

#### Scenario: One bank
- **WHEN** the tail fixtures are built and placed
- **THEN** their routed host operands and device buffers each hold one expert of gate/up and of down, whatever the number of placed experts, besides the shared expert's copies

#### Scenario: One hidden tile
- **WHEN** `verify` runs a `MixedFused` layer with hidden width 64
- **THEN** every tail check runs, with the same stated sums

### Requirement: The routed-only check writes over sentinels

Before the routed-only down launch, `verify` SHALL set the output to sentinels, and SHALL fail when any output still holds one afterwards.

#### Scenario: Silent zero-gate launch
- **WHEN** the down kernel returns without writing for a zero gate, and the input is all zero, so the earlier output equals the routed reference
- **THEN** `verify` fails, reporting the routed-only output not written

### Requirement: The GDN kernels are checked against the fork's decode path

`verify` SHALL check `gemv_gdn_in_proj` with the MXFP8 checks, reading q, k and v projections from the conv state, and its conv over three steps (two in place, one into a second slot whose source stays untouched). It SHALL run `gdn_recurrence` for 1,000 steps against an f64 reference, check every step's output, and report the state drift after steps 1, 10, 100 and 1,000.

#### Scenario: Flash Next GDN
- **WHEN** `verify` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** both GDN kernels pass below 1/64, the conv state shift is exact, and the drift after 1,000 steps is reported

### Requirement: The GDN recurrence check cannot pass on a partial or misaligned run

Every sampled state drift SHALL count toward the `gdn_recurrence` pass, not only the last. Each step's input row SHALL be packed 16-byte aligned. Nine single steps SHALL start from crafted inputs, each run into a second slot whose source stays untouched and then in place, and match the reference. A plan with a GDN layer whose `gdn_recurrence` kernel is missing SHALL fail `verify`.

#### Scenario: An early state error fails the check
- **WHEN** the drift after step 1 exceeds 1/64 but the outputs and the drift after step 1,000 are within it
- **THEN** the `gdn_recurrence` row fails

#### Scenario: Crafted states
- **WHEN** the single steps run from a 2^126 state with `a = 64`, from a row of 2^24 and 2^-4 whose 2^24 term the update cancels, and from a 2^80 state
- **THEN** each output and state is finite and within 1/64 of the reference, including the nonzero output that the small term and the large outputs give

#### Scenario: Crafted overflow triggers
- **WHEN** the single steps run with q[0] = 2^64, with k[0] = 2^64 (v = 1, beta = 1), and with A_log = 128 and a = -128
- **THEN** each output and state is finite and within 1/64 of the reference in both slots, and a kernel with an unscaled L2 norm or the product gate fails

#### Scenario: Crafted gate inputs
- **WHEN** the single steps run with a = dt_bias = 2^127 and A_log = -89, with a = -2^100, dt_bias = -1 and A_log = 2^100, and with a = -inf, A_log = 128 and a unit key
- **THEN** each state is within 1/64 of the reference (exp(g) about 0.469, 0.692 and 1, the last with h[0] updated to about 0.5000005) in both slots, and a kernel that sums a + dt_bias in FP32, or whose two-sum turns an infinite a into NaN, fails

#### Scenario: A missing recurrence kernel
- **WHEN** the plan has a Gated DeltaNet layer but `gdn_recurrence` is not a generated, loaded kernel
- **THEN** `verify` fails with an error naming `gdn_recurrence`

### Requirement: The GDN recurrence is timed against 35 µs

With `--bench`, `gdn_recurrence` SHALL be timed in place over max(8, ceil(3 x L2 / state bytes)) rotated states, and its row SHALL state the 35 µs budget per layer.

#### Scenario: Flash Next recurrence time
- **WHEN** `verify --bench` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** `gdn_recurrence` reports its time over 24 states beside a 35 µs budget

### Requirement: The router launches write over sentinels and reset their counter

Before each router launch `verify` SHALL set the logits, ids and weights to sentinels, and after each it SHALL require the counter to be 0.

#### Scenario: Lost counter reset
- **WHEN** `moe_router`'s last CTA does not reset the counter
- **THEN** `verify` fails, reporting the counter not reset

### Requirement: The MoE layer bench reads its weights from DRAM

With `--bench` the MoE layer SHALL be timed over rotating, disjoint expert sets: each set routed by its own router copy to the same slots and weights, with its own copy of the experts' bytes and of the shared expert. There SHALL be at least 16 sets, and enough to rotate 3 × L2, when the experts allow it. A rotation under 3 × L2 SHALL be marked L2-resident, and the decode estimate SHALL not use it. A rotation of 3 × L2 or more over fewer than 16 sets SHALL say that some weights may stay in L2.

#### Scenario: Top-1 routing
- **WHEN** `verify --bench` runs for Qwen3-30B-A3B with top-1 routing
- **THEN** the layer is timed over 16 expert sets of 10.0 MB

#### Scenario: Flash Next
- **WHEN** `verify --bench` runs for Flash Next, whose layer reads 35.3 MB, so 3 sets already make 3 × L2
- **THEN** the `moe layer` and `moe layer pdl` rows are timed over 16 expert sets

#### Scenario: Too few experts to rotate
- **WHEN** `verify --bench` runs for a 4-expert top-1 variant
- **THEN** the layer row is marked L2-resident and has no time for the estimate

### Requirement: The BF16 down's reduce order is checked

For a `Bf16Fused` layer with at least two slots, `verify` SHALL run `moe_down` on a fixture whose slot 0 lane partials are ±2^30 and whose slot 1 contributes 1/8, and SHALL require BF16 1/8.

#### Scenario: Partials mixed across slots
- **WHEN** `moe_down` sums lane partials across slots before the warp reduce
- **THEN** `verify` fails, reporting the slot partials mixed

### Requirement: The MoE bench sets survive a tie at the routing cutoff

Before the MoE layer's bench sets are built, no unselected expert SHALL tie the last selected one at the routing cutoff. The layer fixture SHALL plant such a tie and give every tied expert a router row whose logit is exact and below every other, then read the selection again.

#### Scenario: A tie at the routing cutoff
- **WHEN** an unselected expert's logit ties the last selected one
- **THEN** its logit is lowered before the sets are built, and every set routes to its own experts

#### Scenario: The rotation without the lowering
- **WHEN** the tied experts are left as they are and one has a lower id than a set member
- **THEN** that set's routing check fails

### Requirement: Every MoE bench set is checked over sentinels

With `--bench`, after the timed launches and outside the timed region, each MoE layer bench set SHALL run once more over sentinels. Its routing SHALL be its own, its outputs, the F9 shared gate included, set 0's bitwise, and every counter 0, on the BF16, F9 and composed paths.

#### Scenario: A set that leaves its output unwritten
- **WHEN** a kernel skips its output write for one rotated set's experts
- **THEN** the layer row fails, naming that set

#### Scenario: A set that leaves the F9 gate unwritten
- **WHEN** the F9 gate/up skips its shared-gate write for one rotated set
- **THEN** the layer row fails, naming that set

### Requirement: Every timed QSA select launch writes a checked output

With `--bench`, each `qsa_index_select` launch, the warm-ups included, SHALL write its own output slot, set to a sentinel first. After timing, outside the timed region, every slot SHALL equal the selection and the counter SHALL be 0.

#### Scenario: The final timed launch skips its write
- **WHEN** the final timed launch writes its selection somewhere other than its slot
- **THEN** the select row fails, naming that launch

#### Scenario: Flash Next
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --bench` runs on spark-5
- **THEN** every select row says every launch's output was checked

### Requirement: The final timed MoE launch is checked before the reruns

With `--bench`, every MoE layer path SHALL give the final timed launch its own router and stage outputs, set to sentinels before timing and written by no earlier launch. After timing they SHALL hold the routing of the set that launch ran and set 0's outputs bitwise, with every counter 0.

#### Scenario: A fault in the final timed launch
- **WHEN** only the final timed launch writes a wrong output
- **THEN** the layer row fails, naming the set that launch ran

#### Scenario: A write skipped by the final timed launch
- **WHEN** only the final timed launch skips a write, such as the F9 shared gate
- **THEN** the layer row fails, naming the set that launch ran

### Requirement: The low router row is finite or refused

`moe::low_row` SHALL use the smallest power of two, at least 1, whose product with x's largest entry reaches 2 x bound, chosen by exact comparison. It SHALL return an error unless x is finite and not all 0, the bound is a finite number, and that weight and its logit are finite. It SHALL return on every input, including a finite bound for which 2 x bound, its ratio to x, or a doubling of the power of two overflows f64.

#### Scenario: A bound past BF16
- **WHEN** x is [1.0] and the bound is 2^127
- **THEN** `low_row` returns an error, not an infinite weight

#### Scenario: A bound just above a power of two
- **WHEN** x is [1.0, 2^-42] and the bound is 1024 + 2^-42
- **THEN** the weight is -4096

#### Scenario: A bound past f64
- **WHEN** x is [1.0] and the bound is f64::MAX, or x is [0.5] and the bound is 2^1022, or x is [1.0] and the bound is 2^1022 (1 + 2^-52)
- **THEN** `low_row` returns an error promptly instead of looping

### Requirement: The QSA select bench reads its keys from DRAM

With `--bench`, after the select bench's setup and before its warm-ups, `verify` SHALL evict L2 by reading 3 x L2 of other memory on the GPU, and SHALL NOT write that memory, so no dirty line of the eviction's own is written back during a timed launch. Launch n, counting the warm-ups, SHALL read key copy n mod copies, so each key read is its copy's first since the eviction or follows a full 3 x L2 rotation.

#### Scenario: One group of keys
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --bench` times the select at context 5, whose key copies fit in L2
- **THEN** every warm-up and timed launch misses L2 on its key sectors

#### Scenario: Setup leaves dirty lines
- **WHEN** setup has just written the key copies and output slots at context 2,051
- **THEN** the eviction's reads push those lines out of L2 before the warm-ups, and the eviction adds no dirty lines of its own

### Requirement: Every separate recurrence destination is written

Before each `gdn_recurrence` launch into a separate destination, in the single steps and in step 1 of the long run, `verify` SHALL fill that state with a NaN sentinel and the output with BF16 NaN, and SHALL fail if any state element still holds the sentinel afterwards.

#### Scenario: A skipped store into the second slot
- **WHEN** a kernel does not store the zero-valued elements of the updated state when the two state pointers differ
- **THEN** `verify` fails, reporting the elements left unwritten

### Requirement: A second slot's source is compared bit for bit

When `gdn_recurrence` runs into a separate destination, in the single steps and in step 1 of the long run, `verify` SHALL compare the source state with its initial contents bit for bit, so a write that keeps the value but changes the bits (such as -0.0 over +0.0) fails.

#### Scenario: A sign flip on a zero source element
- **WHEN** a kernel writes -0.0 over a +0.0 element of the source while storing the correct destination and output
- **THEN** `verify` fails, reporting the source as written

### Requirement: The QSA select bench runs untimed without memory for its eviction

If the driver has no memory for the select bench's L2 eviction buffer, `verify` SHALL still run every launch, without CUDA timing events, and check every launch's output slot and the counter, report no time for the row and say why, and go on to the next row. Any other error from the eviction SHALL end the run.

#### Scenario: No memory for the eviction buffer
- **WHEN** the eviction buffer's allocation fails with out of memory after the key copies and output slots are allocated
- **THEN** the select row reports its correctness result and no time, its note names the missing eviction buffer, and `verify` goes on to the next row

#### Scenario: No timing without the eviction
- **WHEN** the eviction buffer's allocation fails with out of memory
- **THEN** the row's launches record no CUDA event, so an error from timing cannot skip its slot and counter checks

### Requirement: Every generated kernel is checked or fails verification

After all checks run, `verify` SHALL add a failing row for each kernel with manifest status `generated` that no check covered, naming it and saying whether the engine loaded it. A one-kernel row covers the kernel it is named for. A row for several kernels SHALL be pushed only by its case, once the case recorded a successful launch of each kernel's own function, and covers only those kernels. A case that does not push its row SHALL fail every kernel it names. A `planned` kernel needs no row.

#### Scenario: A check returns without a row
- **WHEN** a generated kernel's lookup fails, or its check no longer pushes a row
- **THEN** `verify` reports a failing row naming that kernel and exits non-zero

#### Scenario: Shipped plans
- **WHEN** `verify` runs on a GB10 for Flash Next, Llama 3.1 8B, and Qwen3-30B-A3B in BF16 and NVFP4
- **THEN** every generated kernel has a row and no row reports an unchecked kernel

#### Scenario: Rows named for several kernels
- **WHEN** decode attention's row (`attn_decode (split+combine)`) or a `moe layer` row is pushed after its check found and launched every kernel it names
- **THEN** the split and combine kernels, or that MoE path's kernels, count as checked

#### Scenario: A multi-kernel row is dropped
- **WHEN** decode attention's check pushes no row
- **THEN** `attn_decode_split` and `attn_decode_combine` each get a failing row

#### Scenario: Only some of a shared row's kernels are found
- **WHEN** both decode attention kernels are generated and `attn_decode_split` is found but `attn_decode_combine` is not
- **THEN** no `attn_decode (split+combine)` row is pushed, `attn_decode_combine` gets a failing row naming it, and `verify` exits non-zero

#### Scenario: A shared row's kernel is found but not launched
- **WHEN** both decode attention kernels are found and the check launches `attn_decode_split` but never launches `attn_decode_combine`
- **THEN** no `attn_decode (split+combine)` row is pushed, `attn_decode_combine` gets a failing row saying it had no recorded launch, `attn_decode_split` gets one saying the row was not pushed, and `verify` exits non-zero

#### Scenario: A later case of a shared row lacks a launch
- **WHEN** one decode attention case launches both kernels and pushes its row, and a later case launches only `attn_decode_split`
- **THEN** the later case's row is not pushed, `attn_decode_split` and `attn_decode_combine` each get a failing row for that case although the earlier row covered them, and `verify` exits non-zero

#### Scenario: A case ends without its row
- **WHEN** one decode attention case pushes its row, and a later case launches only `attn_decode_split` and ends (for example by `continue`) without pushing its row
- **THEN** `attn_decode_split` and `attn_decode_combine` each get a failing row naming the later case although the earlier row covered them, and `verify` exits non-zero

#### Scenario: A case's launches end with it
- **WHEN** one decode attention case launches both kernels and ends without its row, and the next case launches only `attn_decode_split`
- **THEN** the next case's row is not pushed and `attn_decode_split` and `attn_decode_combine` each get a failing row for that case

#### Scenario: Shared-row cases do not nest
- **WHEN** a check opens a shared-row case while another is still open
- **THEN** `verify` stops with a panic saying cases do not nest

#### Scenario: Rows are finished with a case open
- **WHEN** code finishes `verify`'s rows while a shared-row case is still open
- **THEN** it does not compile: the open case borrows the rows that finishing consumes

#### Scenario: A case is forgotten instead of dropped
- **WHEN** one decode attention case pushes its row, and a later case launches only `attn_decode_split` and is passed to `std::mem::forget`
- **THEN** finishing the rows stops with a panic instead of returning a table where the earlier row covers both kernels

#### Scenario: A launch's closure opens or ends a case
- **WHEN** a launch starts outside any case, or its closure opens a case or ends one before returning
- **THEN** the launch counts for no case, so a case that needed it gets failing rows

#### Scenario: A launch closure returns Ok without launching
- **WHEN** a launch closure returns `Ok` without launching the function it was given
- **THEN** the launch is still recorded: `verify` trusts its own launch closures, each of which builds its launch from that function

#### Scenario: Cases, launches and rows are one accumulator
- **WHEN** one decode attention case pushes its row and a later case ends without its row
- **THEN** the table `verify` returns has the later case's failing rows, since there is no second launch log for them to be queued on

#### Scenario: A launch is recorded under the function that ran
- **WHEN** a check launches the function the engine loaded for `attn_decode_split`
- **THEN** only `attn_decode_split` counts as launched: the launch takes its entry and function from one lookup, and no caller names the kernel

#### Scenario: A shared row's launch returns an error
- **WHEN** the launch of a kernel a shared row covers returns an error
- **THEN** `verify` stops with an error naming that kernel and exits non-zero

#### Scenario: A shared row's label matches a kernel's name
- **WHEN** a shared row is labelled with a generated kernel's name that is not among the kernels it was pushed for
- **THEN** that kernel still gets a failing row unless another row covers it

### Requirement: The 12-bit GEMV is checked bitwise against the BF16 GEMV

`verify` SHALL run the 12-bit GEMV and the BF16 GEMV of the same shape on the same weights and require bitwise-equal
outputs, as well as the usual f64 reference tolerance. The weights SHALL include rows with escapes: an escape in
the first column, one in the last column, zeros and subnormals, and a row at the per-row limit whose escapes
include normal values large enough that a wrong or missing entry changes the row's output.

#### Scenario: Equal
- **WHEN** `verify` runs on a plan with a packed linear
- **THEN** its row passes only if every output's bits equal the BF16 GEMV's

#### Scenario: A wrong exponent base
- **WHEN** one row's base in the row table is off by one
- **THEN** the row fails

#### Scenario: A wrong escape value
- **WHEN** the last normal-valued escape of the row at the per-row limit has its sign flipped in the escape table
- **THEN** the row fails

### Requirement: The check's escapes fit the matrix it runs on

A matrix whose escape table is smaller than the check's escapes together SHALL get as many of them as its table
holds: the corner escapes first, then the limit row with what is left (none in a matrix of fewer than three rows).
The result row SHALL report how many escapes it ran with.

#### Scenario: A matrix too small for the full escape set
- **WHEN** `verify` runs on a packed linear of 32 rows by 512 columns (32 escape entries)
- **THEN** its weights pack, with the four corner escapes and 28 in the limit row, and the row says so

### Requirement: The 12-bit GEMV is timed against the BF16 GEMV on the same weights

Under `--bench`, `verify` SHALL time the 12-bit GEMV and the BF16 GEMV of the same shape in one run, with weights
that do not stay in L2 between launches, and report each kernel's time, its bandwidth on its own bytes and the
time ratio.

#### Scenario: Bench row
- **WHEN** `verify --bench` runs on a plan with a packed `lm_head`
- **THEN** it prints the packed kernel's microseconds and GB/s on its packed bytes, and the BF16 kernel's on its bytes, from the same run

### Requirement: The 12-bit down kernel is checked bitwise against the BF16 down kernel

For a plan with packed down linears, `verify` SHALL run each down kernel's existing checks (the f64 `GatedResidual`
reference with and without a pending combine, and the replay) on weights packed by the loader's packer, and SHALL
also run the BF16 down kernel of the same shape on the unpacked weights and require the combined state, the
normalized streams and the down rows to be bitwise equal for every input.

#### Scenario: Equal
- **WHEN** `verify` runs on a plan with packed down linears
- **THEN** each down kernel's row passes only if every output's bits equal the BF16 down kernel's

### Requirement: The down check's weights hold the escapes that can go wrong

The weights of the 12-bit down check SHALL include escapes in the first and last columns of a stream, in a down row
and in an injection row, and a row at the per-row limit that holds normal values large enough to change the row. In
each matrix, an escape at the first column of a stream after the first SHALL be a nonzero normal value large enough to
change its row, so that a decoder reading zero in its place fails.

#### Scenario: Planted escapes
- **WHEN** the check packs its weights for Flash Next's down kernels
- **THEN** the down matrix and the injection matrix each hold an escape in a first and a last stream column, and one down row holds 64 escapes

#### Scenario: A wrong exponent base
- **WHEN** one row's base in a row table is off by one
- **THEN** the row fails

#### Scenario: A wrong escape value
- **WHEN** the last normal-valued escape of the row at the per-row limit has its sign flipped
- **THEN** the row fails

#### Scenario: A zeroed stream-boundary escape
- **WHEN** the value of a nonzero escape at a stream's first column is replaced by zero, in the down matrix or in the injection matrix
- **THEN** that row's output changes and no other output does, and the check reports it caught

### Requirement: The 12-bit down kernel is timed beside the BF16 down kernel

Under `--bench`, `verify` SHALL time the 12-bit down kernel as it times the BF16 one (rotated copies of the packed
rows, plain and PDL-chained rows, and the `hc_mixer` row), and SHALL time the BF16 down kernel of the same shape in
the same run in the same mode for each of those rows (plain, PDL-chained when the plan without 12-bit storage chains
it, and the whole mixer with the BF16 down kernel) and report its time and the ratio on that row.

#### Scenario: Bench rows
- **WHEN** `verify --bench` runs on a plan with packed down linears
- **THEN** `gemv_hc_down_inject`, its PDL-chained row, `hc_mixer` and its PDL-chained row report the 12-bit kernel's times with bandwidth on its packed bytes, and each row also reports the BF16 kernel's (or BF16 mixer's) time in the same mode from the same run and the time ratio

### Requirement: The 12-bit down kernel is also timed without escapes

Under `--bench`, each 12-bit down kernel's row SHALL also report the kernel's time on zeroed packed rows and tables
(the escape-free workload the `hc_mixer` row times), plain and PDL-chained, with its ratio to the BF16 kernel.

#### Scenario: Escape-free rows
- **WHEN** `verify --bench` runs on a plan with packed down linears
- **THEN** `gemv_hc_down_inject` and its PDL-chained row each report an escape-free 12-bit time and its ratio to the BF16 kernel's time in the same mode

### Requirement: Grouped prefill checks replay routes from a real prefill

`verify --moe-routes <dir>` SHALL read a layer's routes (token count, k, then per token k expert ids and k routing weights) and build two chunks from it:
- a 4K chunk: the layer's first 4,096 tokens;
- a 16K chunk: all the layer's tokens, then its first tokens again until there are 16,384.

Without the flag, each grouped prefill row SHALL be a skip naming the flag.

#### Scenario: Flash Next routes
- **WHEN** `verify --moe-routes <probes>/SHA-759-moe-prefill-routes/routes` runs for Flash Next
- **THEN** the grouped rows run on a 4,096-token and a 16,384-token chunk, the second built from 14,568 real tokens and 1,816 repeated ones

#### Scenario: No routes
- **WHEN** `verify` runs for Flash Next without `--moe-routes`
- **THEN** each grouped prefill row is reported as skipped with a message naming `--moe-routes`, and no row reports a pass

#### Scenario: Malformed file
- **WHEN** a route file is shorter than its header says, or names an expert id of at least the model's experts
- **THEN** `verify` fails naming the file and the first bad token

### Requirement: Grouped prefill inputs cover the scale range per expert

The grouped checks SHALL use random expert weights whose `down` `input_scale` values span at least 743x across the layer's experts, as in the checkpoint's layer 47, and whose scale bytes cover every normal E4M3 exponent. The activations SHALL be random BF16 rows with some all-zero 16-value blocks.

#### Scenario: Wide down scales
- **WHEN** the grouped inputs are generated
- **THEN** the largest `down` `input_scale` divided by the smallest is at least 743, and each normal E4M3 exponent appears in some weight scale byte

### Requirement: Each grouped prefill stage is checked against its own reference

On each replayed chunk, `verify` SHALL check:
- `quant_fp4_rows` bitwise against the host quantizer;
- the `gate_up` intermediate, dequantized, against the f64 SiLU(gate) x up within the range that rounds to its stored code at its block's scale, plus the scaled tolerance;
- the `down` accumulator against an f64 reference that starts from the kernel's own intermediate bytes, within the scaled tolerance.

Each check SHALL cover sampled tokens across all columns and every row of sampled columns.

#### Scenario: Both chunks on GB10
- **WHEN** `verify --moe-routes` runs for Flash Next on a GB10
- **THEN** every stage passes on the 4K and the 16K chunk

#### Scenario: Mutations are caught
- **WHEN** the `gate_up` epilogue uses expert 0's `down` `input_scale` for every expert, or a ragged M-tile skips its last row, or the routing weight is applied twice
- **THEN** a stage check fails

### Requirement: The gate_up check follows saturation and checks block scales

In a `gate_up` block whose scale saturated at 448, the check SHALL compare a reference value beyond the block's range as that range's bound. On rows checked in every column, each block's scale byte SHALL be within one E4M3 code of the f64 scale, amax / 6 / `input_scale`, rounded to its nearest E4M3 code (ties to even, saturating at 448), so the bound is one representable step at an exponent boundary and in the subnormal range too.

#### Scenario: Saturated block
- **WHEN** a block's f64 values exceed 6 x 448 x `input_scale` and the kernel stores scale 448 with code 6
- **THEN** those values pass

#### Scenario: A block given too large a scale
- **WHEN** a fully checked row's block holds small values with the largest scale byte, so every code rounds to 0 within half a step
- **THEN** the `gate_up` check fails on the block's scale

#### Scenario: A scale two codes below the reference at an exponent boundary
- **WHEN** a block of [12, 0, ...] at `input_scale` 1 (reference scale 2.0) is stored with scale 1.75 and code 6
- **THEN** the check fails, though 1.75 is within 1/8 of 2.0; scale 1.875 passes

#### Scenario: A value rounded up across the narrow side of its code's range
- **WHEN** a block of [6, 3.25, 0, ...] at scale 1 stores 4 for 3.25
- **THEN** the check fails: 4's range starts at 3.5, though 3.25 is within 4's wider half gap of 1

### Requirement: The two combine modes agree, and the ordered one repeats exactly

`verify` SHALL run the atomic and the ordered `down` paths on the same intermediate, each over an accumulator preset to the same nonzero values. The ordered path SHALL be within tolerance of the reference, and SHALL give bitwise identical accumulators when run again over NaN sentinel rows. The atomic path SHALL be held, at every token and column, to the layer check's atomic bound around the ordered path, and not to the tolerance.

#### Scenario: Ordered repeat
- **WHEN** the ordered path runs twice on the 16K chunk
- **THEN** the accumulators are bitwise identical, the ordered path is within tolerance of the reference, and the atomic path is within its bound of the ordered one

#### Scenario: Combine skips a slot
- **WHEN** `moe_prefill_combine` leaves out each token's last slot
- **THEN** the ordered path's reference check fails

#### Scenario: Correct adds over the tolerance
- **WHEN** the atomic path leaves 14.4375 where the ordered path leaves 14.6875, from a preset of -0.72265625 and ten rows added in an order whose running sum passes 26, and the largest sampled output is 15.875
- **THEN** the atomic check passes at 0.18 of the bound, although 0.25 / 15.875 is over 1/64

#### Scenario: Atomic path skips one row
- **WHEN** the atomic path leaves out one routed row's add on the Flash Next 4K chunk
- **THEN** the atomic check fails and names that row's token

#### Scenario: Ordered run leaves a row unwritten
- **WHEN** the ordered repeat does not write one routed row, so its NaN sentinel stays
- **THEN** the check fails: the atomic bound is computed from the preset and from the rows that repeat wrote

### Requirement: The grouped prefill bench reports per-layer time against its floor

With `--bench` and `--moe-routes`, `verify` SHALL time the quantizer, `gate_up`, the atomic `down` path, and the ordered `down` with its combine on each chunk, reading the experts from DRAM. It SHALL report:
- per-layer ms;
- the layer's weight floor: the touched experts' weight and scale bytes over the target's measured DRAM bandwidth;
- TFLOP/s for `gate_up` and for `down` separately, from routed rows (padding not counted), against the 498 TFLOP/s peak.

#### Scenario: Flash Next 16K chunk on GB10
- **WHEN** `verify --bench --moe-routes` runs for Flash Next on spark-5
- **THEN** it prints the 16K chunk's per-layer ms beside its weight floor, and `gate_up` and `down` TFLOP/s on separate rows

#### Scenario: Experts not reread from L2
- **WHEN** a timed stage runs, every launch of its iteration n reading copy n mod c of the expert table
- **THEN** c is the fewest copies for which, in every timed stage (`gate_up` alone; `down` alone, one launch per N group; and `gate_up` then `down`), the launches between two runs of one launch on one copy read at least 3 x L2 bytes of expert weights and scales, c x the stage's bytes less that launch's own, since a launch's blocks have no fixed order and may read one expert last in one run and first in the next

#### Scenario: 82 experts
- **WHEN** a chunk's routes touch 82 Flash Next experts (`gate_up` reads 151,142,400 bytes a launch, `down` 75,571,200 over its N groups)
- **THEN** the bench rotates over 2 copies: with one copy nothing is certain to run between two runs of the single `gate_up` launch, and 83 or more experts need 2 as well

#### Scenario: Ten experts
- **WHEN** every token routes to the same ten Flash Next experts (`down` reads 9,216,000 bytes over 10 N groups at 16K and 4 at 4K)
- **THEN** the bench rotates over 9 copies: between two runs of one `down` launch on one copy the others read 82,944,000 bytes less that launch's own 921,600 at 16K (2,304,000 at 4K), at least 3 x 24 MiB, where 8 copies would read less

#### Scenario: Cost of a fixed order
- **WHEN** the bench runs on a chunk
- **THEN** a row gives the time of the ordered `down` with its combine and its ratio to the atomic `down`, and the per-layer ms stays the atomic path's

### Requirement: Width variants are checked against f64

For every generated width variant, `verify` SHALL give each of the M rows its own seeded input and check every row
against the f64 reference with the existing tolerance. A failure SHALL name the kernel, the width and the row. A width
variant that is `planned` SHALL be listed as skipped.

#### Scenario: Flash Next at width 5
- **WHEN** `verify` runs for `configs/qwen3.8-flash-next-nvfp4.json` with `--verify-rows 5`
- **THEN** every generated `_m5` dense GEMV, `moe_router_m5` and the width-5 MoE layer are checked against f64, and the report shows the width beside each name

### Requirement: Width variants match M = 1 bitwise per row

For every generated width variant, `verify` SHALL check every row bitwise against the M = 1 kernel run on that row
alone, once with distinct rows and once with all M rows equal to row 0, so rows that interact cannot pass by
coincidence. A mismatch SHALL fail the check and name the kernel, the width and the row.

#### Scenario: A row that leaks
- **WHEN** a width-8 kernel adds any part of row 3's activations into row 2's output
- **THEN** the bitwise row check fails for row 2 at width 8, even if row 2 is within the f64 tolerance

### Requirement: The GDN conv rows are checked against chained M = 1 launches

For the conv channels of `gemv_gdn_in_proj_m<M>`, the M = 1 reference SHALL be M launches run in order, each fed the
conv state the previous one wrote. Every conv state block the variant writes SHALL also be compared bitwise with the
state the matching launch wrote.

#### Scenario: Conv state written per token
- **WHEN** `gemv_gdn_in_proj_m5` writes a state block for row 3 that differs from the state the fourth chained M = 1 launch wrote
- **THEN** the check fails and names the kernel, width 5 and row 3

### Requirement: The verify MoE layer is checked across its distinct-expert range

`verify` SHALL check the width-M MoE layer with at least these routings:

- all rows routed to the same experts (U equal to the experts per token);
- rows reaching U_max: no expert shared when the layer has at least M x top-k experts, otherwise every expert;
- one case from recorded Flash Next routes.

For each routing the check SHALL compare every row's output bitwise with the M = 1 layer, and SHALL check that work
past U wrote nothing, by filling its outputs with sentinels first.

#### Scenario: Recorded routes
- **WHEN** the width-5 layer runs on five recorded decode positions whose routes give U = 33 at some layer
- **THEN** each row's output equals its M = 1 output bitwise, and the sentinel outputs are unchanged

#### Scenario: Capped U_max
- **WHEN** the width-8 layer has 64 experts and selects 10 per row
- **THEN** its U_max routing reaches 64 distinct experts over 80 selections

### Requirement: Width variants are timed against M = 1 in the same session

With `--bench`, each generated width variant SHALL be timed with the same DRAM-rotation rule as its M = 1 kernel.
Its weight GB/s SHALL be reported beside the M = 1 GB/s measured in the same session, as a percentage.

The width-M MoE layer SHALL report bytes as U × the bytes of one expert, plus the shared expert, for the U of each
routing it times.

#### Scenario: Dense GEMV at width 5
- **WHEN** `verify --bench --verify-rows 5` runs for Flash Next on a GB10
- **THEN** `gemv_lm_head_m5` reports its GB/s and its percentage of `gemv_lm_head` from the same run

### Requirement: The verify-step estimate sums only generated kernel classes

With `--bench`, the report SHALL include a per-step estimate for each verify width. Both its width side and its M = 1
side SHALL sum only the kernel classes that have a generated variant at that width, and the estimate SHALL state how
many classes it sums. A `planned` variant SHALL NOT be timed; it is listed as skipped. The GDN recurrence is one of these classes.

#### Scenario: Default storage at width 5
- **WHEN** `verify --bench --verify-rows 5` runs for Flash Next with the default `auto` storage
- **THEN** `gemv_hc_down_inject_m5`, `gemv_hc_down_final_m5` and `gdn_recurrence_m5` are timed, and the width-5 estimate sums 12 kernel
  classes, as it does with `--bf16-storage checkpoint`

#### Scenario: A planned class is left out
- **WHEN** a kernel class's width-5 variant is `planned`
- **THEN** it is listed as skipped and not timed, and the width-5 estimate sums one class fewer and says so

#### Scenario: Per-step estimate
- **WHEN** `verify --bench --verify-rows 5,8` runs for Flash Next on a GB10
- **THEN** the report prints a width-5 and a width-8 step estimate, each with the U it assumed for the MoE layers

### Requirement: A width row records its occupancy

The row of each generated BF16, MXFP8 or 12-bit width variant SHALL record the kernel's registers per thread and CTAs
per SM as NVRTC compiled it. A 12-bit GEMV row SHALL also say whether its CTAs per SM match what the plan assumed. A
HyperConnection down width row SHALL record its registers and CTAs per SM, with no plan comparison. A planned variant
records no registers or occupancy.

#### Scenario: 12-bit lm_head at width 4
- **WHEN** `verify --bf16-storage bf12 --verify-rows 4` runs for Flash Next on a GB10
- **THEN** the `gemv_lm_head_m4` row states its registers and CTAs per SM and whether they match the plan's

#### Scenario: HyperConnection down at width 8
- **WHEN** `verify --verify-rows 8` runs for Flash Next on a GB10, with either storage
- **THEN** the `gemv_hc_down_inject_m8` row states its registers per thread and CTAs per SM

### Requirement: A 12-bit width variant is timed over its packed bytes

With `--bench`, a generated width variant of a linear stored in the 12-bit form SHALL report GB/s over its packed
bytes, beside the 12-bit M = 1 kernel's GB/s from the same session.

#### Scenario: 12-bit lm_head at width 5
- **WHEN** `verify --bench --bf16-storage bf12 --verify-rows 5` runs for Flash Next on a GB10
- **THEN** `gemv_lm_head_m5` reports GB/s over the packed bytes and its percentage of the 12-bit `gemv_lm_head` from the same run

### Requirement: The prefill router and top-k are checked against f64

`verify` SHALL check the prefill router on random BF16 inputs and router weights for a 4,096-token chunk:
- each f32 logit against an f64 reference, within a bound on f32 accumulation error;
- every token's ids and weights against `moe::route` on the device's own logits;
- the ids against a routing of the f64 logits, where a mismatch is a cutoff tie only if f32 logits within each expert's own bound make the selection possible, an exact tie going to the lower id as the device's top-k gives it.

#### Scenario: Flash Next router
- **WHEN** `verify` runs for Flash Next on a GB10
- **THEN** the router row passes with every token's ids equal to `moe::route` on the device logits, and the count of tokens with a cutoff tie is reported

#### Scenario: Top-k swaps two experts
- **WHEN** the top-k writes a token's 9th and 10th ids in the wrong order
- **THEN** the top-k row fails, naming the token

#### Scenario: Interval ends that touch
- **WHEN** a token's f64 logits are 0 and 0 with zero bounds, and the device selects expert 1 of experts 0 and 1
- **THEN** the selection fails as unreachable, because expert 0 wins that exact tie; with the ids the other way round it passes, and the same holds for logits -0 and +0

#### Scenario: Interval ends between two f32 values
- **WHEN** a token's f64 logits are 1 and 1 + 2^-23 with bounds of 2^-24, and the device selects expert 0 of experts 0 and 1
- **THEN** the selection fails as unreachable, because expert 0's f32 logit is at most 1 and expert 1's at least 1 + 2^-23

#### Scenario: An interval end that rounds onto an f32 value
- **WHEN** a token's f64 logits are 0.75 and 1 with bounds of 0.25 - 2^-55 and 0, and the device selects expert 0
- **THEN** the selection fails as unreachable, though 0.75 + (0.25 - 2^-55) rounds to 1 in f64; with a bound of exactly 0.25 it passes

#### Scenario: An expert whose bound holds no f32 value
- **WHEN** a token's f64 logits are 0, 1 and -4 - 2^-22 with bounds of 2, 0.25 and 0, and the device selects expert 0 where the f64 routing selects expert 1
- **THEN** the check fails naming expert 2, because no f32 logit lies within its bound, though expert 2 is far from the cutoff

### Requirement: The device route table is checked bitwise against the host table

`verify --moe-routes` SHALL build the device route table for each present layer's replayed routes at 4,096 and 16,384 tokens, and for the router's own ids. It SHALL compare every field bitwise with the host table built from the same ids and weights. A mismatch fails the row, naming the layer, the field and the first differing index.

#### Scenario: Flash Next's 48 route files
- **WHEN** `verify --moe-routes <probes>/SHA-759-moe-prefill-routes/routes` runs for Flash Next
- **THEN** 96 replayed-route tables and the router-produced table equal the host tables

### Requirement: The MoE prefill layer is checked against a staged f64 reference

`verify --moe-routes` SHALL run a whole layer call in ordered mode on a 4,096-token chunk (the plan's chunk if smaller) and compare its output with an f64 reference. The reference takes the device's ids and routing weights, its quantized shared activations, the shared expert's MXFP8 weights and the routed experts, and SHALL agree below 1/64. The atomic mode SHALL agree with the ordered one within its bound, column by column.

#### Scenario: A plan of another chunk size
- **WHEN** the verified plan is not 16,384 tokens
- **THEN** the layer check runs on that plan's own kernels, at its chunk if under 4,096 tokens, and again on kernels generated for 16,384 tokens, which also replay the route tables and run the bench

#### Scenario: Flash Next layer
- **WHEN** the layer check runs on random experts, a random shared expert and router, and 4,096 tokens
- **THEN** the ordered output's largest difference from the reference, over the largest magnitude among the reference values checked, is below 1/64 (so an all-zero reference admits only a zero output, and a NaN or infinite difference fails), a repeat is bitwise identical, and the atomic output is within its bound of the ordered one

#### Scenario: Atomic adds round at the running sum
- **WHEN** a token's routed rows partly cancel its shared output, or its running sums round past a power of two above the exact sum
- **THEN** the atomic bound for a column is (nz + 1) half-steps plus each row's own BF16 rounding plus the ordered f32 sum's error, with the half-step taken at U = (1 + 2^-8)^(k+1) × (|seed| + Σ|row|), which bounds every rounded running sum in any order; nz counts rows that are not zero in BF16

#### Scenario: Shared expert left out
- **WHEN** the layer call skips the shared expert's write
- **THEN** the layer row fails, naming the first token whose shared part is missing

### Requirement: The layer call's routed intermediate is checked from x alone

The layer check SHALL compare the call's quantized x bitwise with the host quantizer, and sampled intermediate rows with the host's f64 `gate_up` of the host-quantized x. It SHALL poison every scratch buffer before each call, and require the atomic call's quantized x and intermediate to equal the ordered call's bitwise.

#### Scenario: A routed stage that did not run
- **WHEN** the layer call skips the routed `gate_up` in either mode
- **THEN** the `gemm_moe_gate_up_fp4` row fails, because the intermediate is checked from x alone and the poisoned scratch is left in place

### Requirement: The MoE prefill bench covers every replayed layer

With `--bench --moe-routes`, `verify` SHALL time each stage at 16,384 tokens: router GEMM, top-k, route table, shared expert, `gate_up` and `down`. The quantizer of x serves both kinds of expert, and its time SHALL count in the shared expert's. Weights are read from DRAM. It SHALL print:
- the routed stages per present layer;
- the sums over the present layers for routed experts, router and top-k, route table, shared expert, and the total;
- vLLM's routed-only bars beside the routed sum.

#### Scenario: All 48 layers
- **WHEN** all 48 route files are present
- **THEN** the bench prints 48 per-layer rows and "MoE ms per 16K prefill" for routed, router, routing, shared and total, with the routed sum beside 1,766 ms (vLLM real text, 36.8 ms × 48) and 1,366 ms (vLLM random tokens)

#### Scenario: One route file
- **WHEN** only `l47.bin` is present
- **THEN** the bench times layer 47 alone and says that the sums cover 1 of 48 layers

### Requirement: Real-weight MoE prefill matches decode

`load-weights --check-moe-prefill` SHALL load the checkpoint, then run one MoE prefill layer call for layers 0 and 47 on 64 random tokens of unit RMS. Each token SHALL be compared, stage by stage, with the decode MoE kernels run on that token alone. Where the ids agree, both stages SHALL pass. Differing ids SHALL count only as a reported cutoff tie within the logit bound.

#### Scenario: Flash Next checkpoint
- **WHEN** the check runs on spark-5 with the reference checkpoint loaded
- **THEN** both layers pass, and it prints the largest difference and the number of tokens with a cutoff tie

#### Scenario: The comparison is staged on the prefill's rounding
- **WHEN** a token is compared
- **THEN** decode's `gate_up` takes x rounded to NVFP4 at the layer's gate/up `input_scale` (the shared slot takes x rounded to MXFP8, and the shared gate takes x), and each routed slot's stored intermediate row is within 3 steps of decode's activation, a step being the row block's E4M3 scale times the expert's `down` `input_scale`, and each block's scale is one the prefill's quantizer could pick near decode's block and could pair with the block's largest code, so a block of scale byte 0 holds only zero codes
- **AND** the prefill's BF16 shared activation differs from decode's by less than 1/64 of decode's largest value for that token, and the stored quantized one equals the host quantizer's of it, byte for byte
- **AND** decode's `down` takes the stored routed rows and the stored shared activation, dequantized, and each token's largest difference between the prefill's ordered-mode output and decode's, over the largest magnitude of decode's output for that token, is held below 1/64 (zero or NaN as above)
- **AND** the prefill's atomic-mode output is held to the atomic bound against its ordered output
- **AND** the difference from plain W4A16 decode (about 0.1 on Flash Next) and the count of intermediate values rounded differently are printed for information

### Requirement: Rotated benches evict L2 before their warm-ups

With `--bench`, a back-to-back row whose launch n reads copy n mod copies of its data, one copy included, SHALL first evict L2 by reading 3 x L2 of other memory on the GPU, SHALL wait for that read, and SHALL count its warm-ups in n. The eviction buffer SHALL be allocated once per run. A row without copies, such as `rmsnorm`, SHALL NOT evict. PDL-chained rows and the QSA select bench keep their own rules.

#### Scenario: Setup wrote the copies just before the timing
- **WHEN** `verify --bench` times `gemv_shared_down` for `configs/qwen3.8-flash-next-nvfp4.json`, whose setup has just written its weight copies
- **THEN** the eviction's read replaces those lines in L2 before the first warm-up

#### Scenario: Warm-ups and timed launches read different copies
- **WHEN** `gdn_recurrence` is timed over 24 rotated states after 3 warm-ups
- **THEN** the warm-ups update states 0 to 2 and the first timed launch updates state 3

#### Scenario: The final timed launch of the MoE layer bench
- **WHEN** a MoE layer path checks the outputs of its final timed launch
- **THEN** the launch and its expert set are found by counting the warm-ups, and no earlier launch wrote those outputs

#### Scenario: One copy is the whole rotation
- **WHEN** `verify --bench` times the Flash Next `gemv_lm_head`, whose 1.27 GB of weights already exceed 3 x L2, so its rotation is one copy
- **THEN** L2 is evicted before its warm-ups, as for every row with a DRAM rotation rule

#### Scenario: A row that rotates nothing
- **WHEN** `verify --bench` times `rmsnorm`
- **THEN** no eviction is queued ahead of its launches

### Requirement: MXFP8 prefill GEMMs are checked from quantized activations

For each MXFP8 prefill GEMM, `verify` SHALL quantize random BF16 rows on the GPU and check the GEMM of those rows against an f64 reference, on sampled rows across all columns and every row of sampled columns, with both sides of the first tile's edge among them when the output reaches it. It SHALL run at the planned M, at 37 rows fewer, and at half of it (rounded down) with the manifest's grid, the last two at no fewer than 1 row. Neighbouring blocks SHALL have different scales on both sides.

#### Scenario: Flash Next on GB10
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next on a GB10
- **THEN** the six GEMMs pass

#### Scenario: Mutations are caught
- **WHEN** the GEMM reads the first 32-block's scales for the second, or drops the last K step, or scales both rows of a lane's pair by the first row's scale
- **THEN** every GEMM's row fails

#### Scenario: Short plans
- **WHEN** the planned M is 1, 37 or 38
- **THEN** the shorter runs have 1 and 1 rows, 1 and 18 rows, or 1 and 19 rows

### Requirement: The MXFP8 GEMM check covers writes, refusals and ordering

The output SHALL be allocated and filled with sentinels to the end of M's last tile, and at least one row past M. An MXFP8 GEMM's row SHALL fail if a row past M is written, if misaligned values of A, or either side's scales half a copy out of alignment, are not refused by their alignment check, or if a copy on another stream completes while the largest GEMM is held at a host gate.

#### Scenario: Rows past M
- **WHEN** the GEMM stores every row of its last tile
- **THEN** its row fails and says that rows past M were written

#### Scenario: Scale alignment not checked
- **WHEN** the host call accepts scales aligned to 4 bytes for a GEMM that copies 16
- **THEN** that GEMM's row fails and says that a misaligned operand was not refused

### Requirement: The MXFP8 quantizer is checked byte for byte

`verify` SHALL compare `quant_mx8_rows`' codes and scales with the host quantizer's on 64 sampled rows and, whatever K is, on every one of its blocks at the edges of the BF16 and E4M3 ranges, and check that nothing past M is written, in a row of its own for each K.

#### Scenario: Scale one power of two too large
- **WHEN** the quantizer doubles every block's scale
- **THEN** its row fails with the number of differing blocks

### Requirement: MXFP8 prefill kernels are timed one launch at a time from DRAM

With `--bench`, `verify` SHALL time the quantizer and each MXFP8 GEMM at the planned M over 41 launches, each alone on an idle stream after an L2 eviction. It SHALL report their median as the kernel's time, print their 10th and 90th percentiles in the row, and report the GEMM's TFLOP/s from the median. The quantizer's time SHALL NOT be part of the GEMM's.

#### Scenario: Flash Next at 16,384 tokens on GB10
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next on spark-5
- **THEN** every GEMM but `gemm_shared_down` runs at 60% or more of the 249 TFLOP/s peak

#### Scenario: Some launches are slow
- **WHEN** a quarter of a kernel's launches take twice as long as the rest
- **THEN** the reported time is that of the rest, and the row's 90th percentile is the slow time

### Requirement: A planned MXFP8 GEMM needs its quantizer

`verify` SHALL fail, naming the kernel, when the plan has an MXFP8 prefill GEMM and the manifest lacks that GEMM or a generated `quant_mx8_rows`.

#### Scenario: Quantizer removed
- **WHEN** only `quant_mx8_rows` is removed from Flash Next's manifest
- **THEN** it is named as missing

### Requirement: The silu_mul check covers every row of its grid

`verify` SHALL launch `silu_mul` on the manifest's grid, with input and output buffers of exactly that many rows, at the
width the kernel was generated for. Each row SHALL have its own input and SHALL be compared with the f64 reference
against its own largest value. It SHALL check the first row launched alone the same way, into its own zeroed output.
With `--bench` it SHALL time that one-row launch and count one row's bytes.

#### Scenario: Flash Next at 16,384 prefill tokens
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next, whose `silu_mul` grid has one block row per token
- **THEN** the check reads and writes only its 16,384-row buffers, compares every row and passes

#### Scenario: Flash Next at 32,768 prefill tokens
- **WHEN** `verify --prefill-tokens 32768` runs for Flash Next, whose `silu_mul` grid has one block row per token
- **THEN** all 32,768 rows are compared and the check passes

#### Scenario: Only the last row is wrong
- **WHEN** a `silu_mul` that gets only the last row of the grid wrong is checked
- **THEN** the check fails and names that row

#### Scenario: Only the one-row launch is wrong
- **WHEN** a `silu_mul` that writes nothing when its grid has one row is checked for a plan whose grid has 2,048 rows
- **THEN** the check fails

#### Scenario: Shared expert of another width
- **WHEN** the prefill layer generates `silu_mul` at a shared expert's width of 1,280 and the routed experts' is 640
- **THEN** the check uses rows of 1,280

### Requirement: The 12-bit HyperConnection down width variant is checked against the 12-bit M = 1 kernel

For a down linear stored in 12 bits, `verify` SHALL pack the check's weights with escapes planted at stream
boundaries in both matrices. It SHALL check each width variant's tokens bit for bit against the 12-bit M = 1 kernel
run on each token alone (down rows, combined state, normalized streams), with distinct and with equal tokens, each with
and without a pending combine, and SHALL name the tokens that differ.

#### Scenario: Tokens match the 12-bit M = 1 kernel
- **WHEN** `verify --verify-rows 2,8` runs for Flash Next with the default storage
- **THEN** the `gemv_hc_down_inject_m2` and `_m8` rows say every token has the 12-bit M = 1 bits, with the number of escapes planted

#### Scenario: A wrong escape at width M
- **WHEN** the width kernel reads a stream-boundary escape from the wrong slot
- **THEN** the row names the tokens that differ from M = 1 and fails

### Requirement: The 12-bit HyperConnection down width variant is timed over its packed bytes without escapes

With `--bench`, each 12-bit HyperConnection down width variant SHALL be timed on zeroed packed rows and tables (the
escape-free workload the 12-bit M = 1 row also times) over rotated copies. It SHALL report GB/s over its packed bytes,
as a share of the 12-bit M = 1 kernel's escape-free GB/s from the same run. That M = 1 time SHALL be reported as its own
timing-only row, `<kernel> escape-free`, which carries the M = 1 row's error; the M = 1 row keeps its time with planted
escapes.

#### Scenario: 12-bit HyperConnection down at width 5
- **WHEN** `verify --bench --verify-rows 5` runs for Flash Next with the default storage on a GB10
- **THEN** `gemv_hc_down_inject_m5` reports its time, GB/s over the packed bytes, and its percentage of the escape-free 12-bit `gemv_hc_down_inject` GB/s from the same run

### Requirement: The verify-step estimate times one workload on both sides

The M = 1 side of a verify-step estimate SHALL time the workload its width side times. For a 12-bit HyperConnection
down class, whose M = 1 row is timed with planted escapes and whose width variants are timed without, the M = 1 side
SHALL use the M = 1 kernel's escape-free time, and with no escape-free time that width SHALL have no estimate.

#### Scenario: The planted escapes do not count toward the M = 1 side
- **WHEN** the 12-bit `gemv_hc_down_inject` row's time with planted escapes changes and its escape-free time does not
- **THEN** neither side of any verify-step estimate changes

#### Scenario: The escape-free time moves the M = 1 side alone
- **WHEN** the 12-bit `gemv_hc_down_inject` escape-free time grows by 1 us
- **THEN** the width-M estimate's M = 1 side grows by M times its launches per token, and its width side is unchanged

#### Scenario: No escape-free time, no estimate
- **WHEN** the rows have the 12-bit `gemv_hc_down_inject` M = 1 time with planted escapes but no escape-free time
- **THEN** no verify-step estimate is printed for a width that includes `gemv_hc_down_inject`

### Requirement: The MoE prefill bench times the routes the table check read

The bench SHALL time the routes the table check read, never reading the files again. A route path whose lookup finds anything but a regular file SHALL fail before any open. A regular file SHALL be opened without blocking, one at a time, and read only if the handle is a regular file with the looked-up device and inode. Only a path that does not exist SHALL be an absent layer; any other failure SHALL fail naming the file. A bench that times no layer SHALL fail rather than print sums.

#### Scenario: Route files replaced after the table check
- **WHEN** a route file is replaced with other valid routes after the replayed tables are checked
- **THEN** the bench times the routes the table check read, not the replacement

#### Scenario: Route file lookup fails
- **WHEN** looking up one layer's route file fails with an error other than not found, while another layer's file is readable
- **THEN** the check fails naming that file, instead of running on the readable layer alone

#### Scenario: Route path that is not a regular file
- **WHEN** one layer's route path, followed through any symlink, is a named pipe, a device or a directory, while another layer's file is readable
- **THEN** the check fails naming that path as not a regular file, without opening it

#### Scenario: Route path replaced after its lookup
- **WHEN** a route path found to be a regular file is replaced, before it is opened, by a named pipe with no writer or by a regular file with a different device or inode
- **THEN** the open returns without blocking and the check fails naming the path, reading nothing from the replacement

#### Scenario: Low descriptor limit
- **WHEN** all 48 layers' route files are present and the process has only a few file descriptors free
- **THEN** the read succeeds, holding one route file open at a time

### Requirement: Input prefill kernels are checked against f64

`verify` SHALL check each input prefill kernel at 1, 8, 9, 10, 100 and the planned number of tokens, from position 0 and from a later position with a full ring, and the PLE with and without a pending block output. The embedded rows SHALL match bitwise, the projections on sampled rows and columns, and every other output in full, against the f64 reference within `verify`'s tolerance.

#### Scenario: Flash Next at 16K
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next on a GB10
- **THEN** all six kernels pass at every length

#### Scenario: A tap read from the wrong token
- **WHEN** the apply kernel reads a run's earlier taps as zero instead of recomputing them
- **THEN** its row fails

### Requirement: Input prefill checks catch writes past the chunk

Every output buffer SHALL hold a poison value before a check and extend past the chunk's last token. After it, a changed value anywhere past the chunk, or in a scratch slot for new ring rows that the chunk does not fill, SHALL fail its kernel's row.

#### Scenario: One extra token written
- **WHEN** the gather writes one row more than the chunk has tokens
- **THEN** its row fails

#### Scenario: Write beyond the next row
- **WHEN** the gather of an 8-token chunk also writes row 9 and leaves row 8 alone
- **THEN** its row fails

### Requirement: A split prompt chunk equals the whole chunk

`verify` SHALL run one prompt as one chunk and as two, and require the same output, ring and token history bitwise. Both parts SHALL hold at least one token, so a one-token chunk is not split. It SHALL also run the decode kernels token by token over 100 tokens, or the planned tokens if fewer, and require the chunk to agree within tolerance.

#### Scenario: Split inside the ring's reach
- **WHEN** 100 tokens are split after 5
- **THEN** the second chunk's output and the final ring equal the whole chunk's

#### Scenario: Plan of one token
- **WHEN** `verify` runs for a plan of one prefill token
- **THEN** no split is made, and the chunk is compared with the decode kernels

#### Scenario: Commit ignores a short chunk
- **WHEN** the commit kernel copies all 9 rows for a chunk of 5 tokens
- **THEN** the ring's row fails

### Requirement: Input prefill kernels are timed alone and as a stage

With `--bench`, `verify` SHALL time each input prefill kernel and the whole PLE stage at the planned tokens, each launch or stage on an idle stream after an L2 eviction, and report the median, the spread and the GEMMs' TFLOP/s.

#### Scenario: Flash Next at 16,384 tokens
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next
- **THEN** it prints a time for each of the six kernels and for the PLE stage's five launches together

### Requirement: Mixer prefill kernels are checked against f64

`verify` SHALL check each mixer prefill kernel at 1, 100, 127, 128, 129 and the planned number of tokens, for a first mixer (no pending block output), a combining mixer and a final mixer (no injection matrix), each kernel from the device's output of the kernel before it. The combined state and the factors SHALL be checked in full. The two products SHALL be checked on sampled tokens in full and on sampled columns for every token.

#### Scenario: Flash Next at 16K
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next on a GB10
- **THEN** every mixer prefill kernel passes at every length

#### Scenario: One stream's partial sum dropped
- **WHEN** the down kernel adds three of the four streams' partial sums
- **THEN** its row fails

#### Scenario: 12-bit down weights
- **WHEN** the plan stores the down weights in 12 bits
- **THEN** the unpacked weights are compared bitwise with the originals, and the mixer checks read the unpacked weights

### Requirement: Mixer prefill checks catch writes past the chunk

Every output and scratch buffer SHALL hold a poison value before a check and extend past what the call may use. After each call, including the first part of a split chunk, a changed value outside the call's own rows SHALL fail its kernel's row.

#### Scenario: Padded rows written
- **WHEN** a kernel also writes the rows that pad a 100-token chunk to a whole tile
- **THEN** its row fails

### Requirement: A split mixer chunk equals the whole chunk

`verify` SHALL run one chunk whole and in two parts, and require the same state, activated rows, injection and output bitwise. Both parts SHALL hold at least one token. It SHALL also run the decode kernels token by token over 100 tokens, or the planned tokens if fewer, and require the chunk to agree within tolerance.

#### Scenario: Split inside a tile
- **WHEN** 100 tokens are split after 37
- **THEN** the two parts' outputs equal the whole chunk's

#### Scenario: Plan of two tokens
- **WHEN** `verify` runs for a plan of two prefill tokens
- **THEN** the chunk is split after the first token

### Requirement: Mixer prefill kernels are timed alone and as a mixer

With `--bench`, `verify` SHALL time each mixer prefill kernel and the whole mixer at the planned tokens, each on an idle stream after an L2 eviction, and report the median, the spread, the products' TFLOP/s and the time of all the model's per-layer mixers together. With the one pass it SHALL time the kernels and the mixer with tiled streams, and the whole mixer with rows beside them.

#### Scenario: Flash Next at 16,384 tokens
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next
- **THEN** it prints a time for each kernel, for one mixer and for 96 mixers, and one for a mixer in rows

### Requirement: QSA prefill kernels are checked against f64

`verify` SHALL check each QSA prefill kernel at 1, 3, 4, 5, 100 and the planned number of tokens, from position 0 and from a position inside a group with more groups before it than a token selects (or as late as the model's positions leave room for the chunk), each kernel from the device's output of the kernel before it.

#### Scenario: Flash Next at 16K
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next on a GB10
- **THEN** every QSA prefill kernel passes at every length

#### Scenario: Chunk as long as the model's positions
- **WHEN** the planned tokens equal the model's positions
- **THEN** the checks run from position 0 and none is refused for passing the positions

#### Scenario: Future token read
- **WHEN** the attention lets a token read the position after its own
- **THEN** its row fails

### Requirement: QSA prefill checks cover every cache value and sampled tokens

The caches, index queries and rotary table SHALL be checked for every token. The selection and the attention SHALL be checked on sampled tokens that include whole blocks at both ends. A selected group MAY differ from the f64 choice only when its score is within f32 rounding of the last kept score.

#### Scenario: Near tie
- **WHEN** two groups' scores at the last place differ by less than f32 rounding and the device keeps the other one
- **THEN** the row passes and reports the token as a near tie

### Requirement: QSA prefill selection is checked on exact ties

`verify` SHALL also run the selection on small integer keys and queries, whose scores collide exactly, with one NaN key, from position 0 and at the last positions the caches hold, and SHALL accept only the reference's groups.

#### Scenario: Tie resolved one id off
- **WHEN** the selection drops the last group kept at a tied score
- **THEN** the exact-tie row fails

### Requirement: QSA prefill attention is checked with NaN values

`verify` SHALL put NaN bytes in V at positions that only some of a block's tokens selected and at the last token's own position, and SHALL require NaN exactly in the outputs that read them and the unchanged run's bits everywhere else. The output buffer SHALL be filled again before that run, and an output that still holds the fill SHALL fail.

#### Scenario: NaN reaches a neighbour
- **WHEN** the attention lets a NaN reach a token of the block that did not select its position
- **THEN** its row fails

#### Scenario: Output left unwritten
- **WHEN** the attention's second pass writes only the outputs that turned NaN
- **THEN** its row fails

### Requirement: QSA prefill checks catch writes past the chunk

Every cache, scratch and output buffer, the raw key ring included, SHALL hold NaN bytes before a check, except the cache contents before the chunk, and SHALL extend past what the call may use. A changed value outside the call's own SHALL fail its kernel's row.

#### Scenario: Raw key ring not written
- **WHEN** the prep leaves the ring as it was
- **THEN** its row fails

#### Scenario: Write past the raw key ring
- **WHEN** the prep writes a slot after the ring's last
- **THEN** its row fails

### Requirement: A split QSA chunk equals the whole chunk

`verify` SHALL run one chunk twice and in two parts and require bitwise equal caches. The output SHALL be bitwise equal too, except that after a cut inside a block of 4 tokens it SHALL agree within tolerance. `verify` SHALL also run the decode kernels token by token over 100 tokens, or the planned tokens if fewer, and require bitwise equal caches and an output within tolerance.

#### Scenario: Split inside a group
- **WHEN** 100 tokens are split after the first, the sixth and the 99th
- **THEN** the caches equal the whole chunk's bitwise

### Requirement: QSA prefill kernels are timed alone and as a stage

With `--bench`, `verify` SHALL time each QSA prefill kernel and the whole stage at the planned tokens from position 0, each on an idle stream after an L2 eviction, and report the median, the spread, the groups read per token and the time of all the model's QSA layers together.

#### Scenario: Flash Next at 16,384 tokens
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next
- **THEN** it prints a time for each kernel, for one layer and for 12 layers

### Requirement: The GDN prefill kernel is checked against f64

`verify` SHALL run `gdn_prefill` for 1, 2, 3, 15, 16, 17 and 100 tokens on every value head, and for the planned length on at
least 8 heads (every head if it is 100 tokens or fewer), against the f64 reference. An output's error SHALL be taken over its head's largest output at that token, and
a state's over its head's largest state value; each SHALL be below 1/64. The
convolution state SHALL match bitwise. A missing kernel SHALL fail `verify`.

#### Scenario: Flash Next chunk
- **WHEN** `verify --prefill-tokens 16384` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** the `gdn_prefill` row passes and reports the largest output and state error and the length each occurred at

#### Scenario: Decorrelated keys under fast decay
- **WHEN** every length runs on q, k and v from the SiLU of a normal distribution with decays near 0.17, as well as on decode's uniform operands
- **THEN** both pass, each with its own row

#### Scenario: Values the kernel does not write
- **WHEN** the kernel skips an output row, a state element or a convolution channel, or writes the row after the chunk
- **THEN** the check fails, because every output starts as a NaN pattern that no arithmetic produces

#### Scenario: A short planned length
- **WHEN** `verify --prefill-tokens 100` or `--prefill-tokens 16` runs
- **THEN** the row reports the lengths that ran, each on every head

#### Scenario: A missing chunk kernel
- **WHEN** the plan holds a `gdn_prefill` plan but the kernel is not generated and loaded
- **THEN** `verify` fails with an error naming `gdn_prefill`

### Requirement: A long GDN prefill chunk is checked on every head

A planned length above 100 tokens SHALL also run split before its last block of 16, and every head's outputs, state and
convolution state SHALL be the whole chunk's, bit for bit.

#### Scenario: A state element skipped in long chunks only
- **WHEN** the kernel leaves one head's state unwritten in chunks of more than 100 tokens, on a head that f64 does not check
- **THEN** the row fails, although every state value is finite

### Requirement: The GDN prefill kernel's average error is checked

From 1,024 planned tokens on, the root mean square error of each head compared at the planned length SHALL be below 2.2e-3 of
its outputs and 4.5e-4 of its state.

#### Scenario: BF16 where the kernel keeps TF32
- **WHEN** the kernel rounds D, the inverse or M to BF16, or leaves `o` unrounded
- **THEN** the root mean square row fails, although the largest error stays below 1/64

### Requirement: Random GDN prefill operands stay off rounding ties

The random operands SHALL keep every convolved value away from a BF16 tie, where FP32 and f64 may round to different
neighbours and both be right.

#### Scenario: A projection on a tie
- **WHEN** a random projection convolves to a value half way between two BF16 values
- **THEN** the projection is moved by one BF16 step before the kernel or the reference reads it

### Requirement: The GDN prefill kernel is checked against decode and against itself

`verify` SHALL compare a 100-token chunk with 100 token-by-token launches of the decode kernels on the same raw projections,
outputs and state within 1/32 (each side may be 1/64 from f64) and the convolution state bitwise. It SHALL compare the chunk
split at 48 tokens with the whole one bitwise, and split at 37 tokens within 1/32. It SHALL fail if any part writes past its own last row.

#### Scenario: Lost state between chunks
- **WHEN** a kernel leaves the convolution state one token old
- **THEN** both the comparison with decode and the split comparison fail

### Requirement: The GDN prefill kernel is checked on crafted tokens

`verify` SHALL run decode's crafted 2^80 state, 2^64 q, 2^64 k and four gate cases through `gdn_prefill`, each as a one-token
chunk and as token 5 of a 16-token block, plus a full decay followed by ordinary tokens and a query nearly orthogonal to
every state row, all within 1/64 of f64. The 2^80 state SHALL sit in a different column in each row.

#### Scenario: Plain norms or gates
- **WHEN** the kernel squares q or k unscaled, sums an overflowing output norm plainly, or adds a + dt_bias in FP32
- **THEN** at least one crafted case fails

#### Scenario: Normalized keys and queries rounded to TF32
- **WHEN** q's terms cancel exactly as BF16 values to a cosine near 5e-5 with every state row, and the kernel rounds normalized instead of raw queries
- **THEN** the orthogonal case fails, where 131,072 random outputs did not show the difference

#### Scenario: State rounded to BF16
- **WHEN** the state values of the orthogonal case need more than BF16's 8 significant bits and fit TF32's 11, and the kernel rounds H0 to BF16 for its products
- **THEN** the orthogonal case fails, whatever the seed, where the largest error over random operands missed the rounding on one seed of six

#### Scenario: Unclamped decay exponents
- **WHEN** the kernel sums the decay exponents of a block without a floor
- **THEN** the full-decay case fails

### Requirement: The GDN prefill kernel's largest cancelling update is checked

`verify` SHALL run decode's cancelling update through `gdn_prefill` and require a finite state within 1/64 of the largest
value before the update.

#### Scenario: 2^24 beside 2^-4
- **WHEN** one token's update cancels a state value of 2^24, alone and inside a 16-token block
- **THEN** every state value is finite and off by less than 2^18

### Requirement: The GDN prefill kernel is timed against its memory floor

With `--bench`, `verify` SHALL time `gdn_prefill` at the planned length and report milliseconds a layer, the milliseconds of
the model's GDN layers together, and the share of the 262.6 GB/s floor reached for the bytes it reads and writes.

#### Scenario: Flash Next bench
- **WHEN** `verify --bench --prefill-tokens 16384` runs for `configs/qwen3.8-flash-next-nvfp4.json` on a GB10
- **THEN** the `gdn_prefill` row reports its time beside a 2.85 ms floor and the total for 36 layers

### Requirement: A width-M HyperConnection down is checked and timed as its two launches

A width down row SHALL run `hc_down_pre_m<M>` and then the row kernel, and compare every token's three outputs bit for
bit with the M = 1 kernel, for distinct tokens and for all tokens equal. When the decode graph would chain both kernels by PDL, it SHALL also run several pairs chained
that way for both token sets, with outputs zeroed first, and compare each pair. With `--bench`, the row's time SHALL be of both launches, so
the verify-step estimate charges both.

#### Scenario: Width 5 down
- **WHEN** `verify --bench --verify-rows 5` runs for Flash Next on a GB10
- **THEN** the `gemv_hc_down_inject_m5` row names `hc_down_pre_m5`, says every token has the M = 1 bits plain and PDL-chained, and reports the time of the two launches together

#### Scenario: A read before the wait
- **WHEN** the row kernel reads the normalized streams before the kernel that writes them has finished
- **THEN** the PDL-chained check reads zeroed values, and the row names the tokens that differ and fails

### Requirement: The shared kernel of a width-M HyperConnection down has its own row

`hc_down_pre_m<M>` SHALL have one row per width, with the bitwise result for the combined state and the normalized
streams it writes, gathered over every down that launches it, and, with `--bench`, its time alone. The verify-step estimate SHALL NOT add that time, which the down
rows already include.

#### Scenario: Width 5 pre-pass
- **WHEN** `verify --bench --verify-rows 5` runs for Flash Next on a GB10
- **THEN** there is one `hc_down_pre_m5` row, which says every token has the M = 1 down's state and normalized streams, and the width-5 estimate sums as many kernel classes as before

#### Scenario: A failure seen behind one down only
- **WHEN** the combined state or a normalized stream differs from M = 1 only in the final down's check
- **THEN** the `hc_down_pre_m<M>` row fails and names that down and its tokens

### Requirement: QSA prefill attention is checked on exactly equal scores

`verify` SHALL run the attention on two positions whose keys each cancel exactly against the query and whose values differ in sign in one dimension, and SHALL compare it with f64.

#### Scenario: Query rounded after scaling
- **WHEN** the attention scales and rounds the query before the dot product
- **THEN** its row fails

### Requirement: QSA prefill key codes differ from f64 only by rounding

Every key code SHALL be checked for every token. It MAY be one step from the f64 reference's. It MAY be further only when a norm, sine or cosine within f32 rounding of a BF16 tie gives exactly that code, and the row SHALL report how many are.

#### Scenario: Norm next to a rounding tie
- **WHEN** a norm rounds to the other BF16 neighbour than in f64 and the rotation's two products nearly cancel, so the key code is two steps off
- **THEN** the row passes and counts the code

#### Scenario: Key code two steps off
- **WHEN** the prep writes a key code two steps from the reference's and no factor is next to a tie
- **THEN** its row fails

### Requirement: QSA prefill lists are well formed

Every block's list SHALL be checked to name each group once, with a mask of tokens the block has.

#### Scenario: Group listed twice
- **WHEN** a block's list names one group for its first token and again for its second
- **THEN** the selection's row fails

### Requirement: The layer call's shared activations are checked stage by stage

The layer check SHALL run the shared expert's separate steps on their own buffers. Their MXFP8 x and MXFP8 activation SHALL equal the host quantizer's byte for byte, the first from x and the second from the steps' BF16 activation. Their gate·up, BF16 activation and down output SHALL be below 1/64 from f64 references, the first two from the host-quantized x and the third from the steps' quantized activation. Every scratch buffer SHALL be poisoned before each call.

#### Scenario: Flash Next layer
- **WHEN** the layer check runs on a random shared expert and 4,096 tokens
- **THEN** both quantized buffers equal the host's, and the three products are below 1/64

#### Scenario: Activation not quantized again
- **WHEN** the layer call's gate·up kernel does not write the quantized activation
- **THEN** the shared activation's row fails, because the poisoned buffer is left in place

#### Scenario: x not quantized
- **WHEN** the layer call skips the quantizer of x
- **THEN** the quantized x's row fails, because the poisoned buffer is left in place

### Requirement: Mixer norm factors are held to an f32 limit

`verify` SHALL fail a mixer prefill kernel whose norm factors differ from f64 factors of the device's combined state by more than 1e-5, relative to the token's largest factor. The limit for BF16 outputs SHALL NOT apply to them.

#### Scenario: Squares taken after the norm weights
- **WHEN** a kernel sums the squares of the values it has already multiplied by the norm weights
- **THEN** its row fails

### Requirement: Mixer prefill checks cover lost small squares and exact buffers

`verify` SHALL run the plan's mixer version, as a first, a combining and a final mixer, on states that hold 16 at elements 0, 8, 16 and 24 of every stream and 1/256 elsewhere. It SHALL do so for one token and for one token more than a down block owns, with input and output buffers of exactly those rows, and hold every stage to the limits of the other mixer checks.

#### Scenario: Squares added one by one
- **WHEN** a kernel adds a thread's 640 squares to one running f32 sum
- **THEN** its norm factor is off by about 1.9e-5 on the first mixer's state, and its row fails

#### Scenario: Both versions
- **WHEN** `verify` runs for Flash Next with and without `--hc-exact`
- **THEN** the rows for 1 and 129 tokens pass

### Requirement: The folded shared expert equals its separate steps

The layer check SHALL require the layer call's quantized x, quantized shared activation and gated shared output to equal the separate steps' byte for byte, in both combine modes. Each folded kernel's row SHALL say how many bytes differ, and any difference SHALL fail it.

#### Scenario: Gate off by one step
- **WHEN** the folded down multiplies one token by a gate 2^-7 larger than the steps' gate
- **THEN** the `gemm_shared_down_gated` row fails and gives the number of differing bytes

#### Scenario: Gate and up swapped
- **WHEN** the folded gate·up takes SiLU of up in place of gate
- **THEN** the `gemm_shared_act` row fails

#### Scenario: Real weights
- **WHEN** `load-weights --check-moe-prefill` runs on the checkpoint
- **THEN** each checked layer's folded output equals its separate steps' byte for byte

### Requirement: The draft head is checked and timed like any dense NVFP4 GEMV

`verify --draft-head` SHALL give `gemv_lm_head_draft` and each of its width variants a row with the checks of the dense
NVFP4 GEMV: checkpoint-format inputs against an f64 reference, the scale and BF16-limit edge cases, and at each width
every row bit for bit equal to the one-row kernel. With `--bench` each SHALL be timed over weights that are not in L2.

#### Scenario: Flash Next on GB10
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --draft-head --verify-rows 2,3,4,5,6,7,8 --bench` runs on a GB10
- **THEN** the eight rows pass below 1/64, and each reports its time and GB/s over 357.6 MB

### Requirement: Verify checks the mixer version of its plan

For a plan with the one pass, `verify` SHALL run the mixer's length, padding, split and decode comparisons on `hc_prefill_combine_down` and the up kernel, with an f64 reference that applies the norm factor where that kernel does. With `--bench` it SHALL time the one-pass kernel in place of the combine and the down kernel. With `--hc-exact` it SHALL check and time the exact kernels.

#### Scenario: Flash Next at 16K
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next on a GB10
- **THEN** every mixer row passes, and a time is printed for the one-pass kernel, the up kernel, one mixer and 96 mixers

### Requirement: Drafter kernels are checked against f64

`verify --drafter <config>` SHALL check every generated drafter kernel at every planned block size against an f64
reference, within 1/64. Each kernel SHALL be fed the device output of the kernel before it. Output past the rows asked
for SHALL be checked to be unwritten, and `verify` SHALL confirm that a selector writing one draft too many fails. The
cases SHALL use only positions and context lengths that the plan has.

#### Scenario: All block sizes
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --drafter configs/qwen3.8-flash-next-dflash2.json` runs on a GB10
- **THEN** each drafter kernel has a passing row for every block size from 2 to 8

#### Scenario: A kernel with no check
- **WHEN** a drafter kernel is generated and no check covers it
- **THEN** `verify` fails and names the kernel

#### Scenario: The shortest window
- **WHEN** the supplied drafter config is checked with `sliding_window` 8
- **THEN** no context is longer than 8 positions, and every kernel passes

#### Scenario: The mask is the last token
- **WHEN** the supplied drafter config is checked with `mask_token_id` 248319
- **THEN** the anchor is another token, and every kernel passes

### Requirement: The overlapped draft pass matches its kernels run one at a time

`verify --drafter` SHALL also launch each round, its context and its block, as one graph in which every kernel may start
before the one ahead of it has finished. At every planned block size every buffer SHALL then hold the same bits as after
the same launches one at a time. Every buffer the pass writes SHALL hold NaN before the graph runs.

#### Scenario: A kernel that reads too early
- **WHEN** a drafter kernel reads its input before it waits for the kernel that writes it
- **THEN** the check fails and names the buffers that differ

### Requirement: Drafter attention is checked at its edges

The drafter's attention check SHALL cover an empty context, a context shorter than the window, one that wraps the cache,
and the first position each row may read. Keys and values outside a row's window SHALL hold NaN in the check.

#### Scenario: A key read from outside the window
- **WHEN** the kernel reads a key at the position just below a row's window
- **THEN** that row's output is NaN and the check fails

#### Scenario: A value only the first row sees
- **WHEN** the keys and values at the first row's lowest position are NaN
- **THEN** the other rows still match the reference, at every block size

### Requirement: Drafter passes are checked with bad device values

`verify --drafter` SHALL run whole passes with the device's anchor at -1 and at the vocabulary's size, and with its
position near both ends of a 32-bit integer and one past the last that fits. A bad anchor's pass SHALL match the reference
with a row of zeros, and SHALL leave the same bits whatever lies beside the tables. A bad position's pass SHALL
leave the cache and attention's split outputs unwritten.

#### Scenario: An unchecked anchor
- **WHEN** a kernel reads the table row before the first or after the last
- **THEN** the check fails

#### Scenario: A position that would overflow
- **WHEN** a 5-row pass finds position 2147483642 on the device
- **THEN** the pass finishes, and the cache and attention's split outputs are unchanged

### Requirement: Candidate selection is checked on ties

The top-16 and selector checks SHALL compare token ids exactly with a host reference, including rows with tied logits at
the cutoff, tied selector scores, and candidates at the first and last token id.
Each draft SHALL be a candidate of its row whose score, after the draft the kernel chose before it, is the best or within
f32 rounding of it. Exactly equal scores SHALL give the lowest token id.

#### Scenario: All logits equal
- **WHEN** every logit in a row is equal
- **THEN** the candidates are token ids 0 to 15

#### Scenario: Two close scores and a distant one
- **WHEN** a row's two best scores are 0.00005 apart and the selector returns the third candidate, or no candidate
- **THEN** the check fails

### Requirement: The drafter matches its reference implementation

`verify-weights` with a drafter SHALL run the real checkpoint on recorded inputs and compare with outputs recorded from
the reference implementation. Fed the recorded input of each stage, each layer's output SHALL be within 1/16 of the
recorded one, and a row's 16 candidates SHALL be distinct tokens that differ from the recorded ones only by tokens tied
at the cutoff. The logits of the candidates both hold SHALL differ by at most 1/128 of the row's largest.

#### Scenario: Wrong rotary layout
- **WHEN** the rotary embedding pairs elements in the interleaved layout instead of the reference's
- **THEN** the first layer's comparison fails

#### Scenario: A recording the drafter cannot run
- **WHEN** a recorded block has too many rows, positions outside the model's range, a token outside the vocabulary, or a context
  that does not fill the window before it
- **THEN** the command fails and names that block before the drafter reads the value

#### Scenario: A head wrong by a constant factor
- **WHEN** every candidate's logit is twice the recorded one and the candidates are the same
- **THEN** the comparison fails

### Requirement: Recorded drafts are reproduced

Fed the recorded candidates, `verify-weights` SHALL choose the recorded drafts, except where the reference's two best
scores are within 0.25 of each other. A block's drafts after such a near tie SHALL NOT be compared, since each draft is
chosen given the one before it. The number of drafts not compared SHALL be printed. A recorded draft that is not one of
its recorded candidates SHALL be refused, naming the run and the draft.

#### Scenario: Recorded blocks
- **WHEN** the recorded blocks are drafted on a GB10
- **THEN** every compared draft equals the recorded one, and the number of drafts not compared is printed

#### Scenario: A clear choice that differs
- **WHEN** a draft differs and the reference's two best scores are more than 0.25 apart
- **THEN** the check fails and names the draft

### Requirement: The drafter's accumulated difference is bounded and reported

`verify-weights` with a drafter SHALL also run each recorded block from its first input to its drafts without replacing
any stage's input. Each layer's output SHALL stay within 1/4 of the recorded one. Drafts that differ from the recorded
ones in this run SHALL be counted and printed, those after a block's first difference included, and SHALL NOT fail the
check.

#### Scenario: A changed draft in the full run
- **WHEN** rounding carried through the layers changes a draft, and every layer stays within 1/4
- **THEN** the check passes and prints how many drafts changed

### Requirement: The draft pass is timed as a whole

With `--bench`, `verify --drafter` SHALL time each drafter kernel alone and the whole draft pass as one captured graph,
at every planned block size, with weights read from DRAM. It SHALL report the bytes read and GB/s of each.

#### Scenario: Four drafts
- **WHEN** `verify --drafter --bench` runs on a GB10 with the lane idle
- **THEN** it reports the 5-row draft pass in ms beside its bytes at 262.6 GB/s

### Requirement: The MTP layer is checked against the CPU reference

`verify` SHALL check the MTP layer on real weights against the CPU reference at its boundaries: the fused input, the
attention output, the MoE output and the final mixer's streams, measured against each tensor's scale as the decode
step's layer boundaries are. The reference SHALL follow the model's reference implementation, not sparkforge's own
formulas.

#### Scenario: Flash Next MTP layer
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --mtp 4` runs the MTP check from a prefilled prompt (without
  `--mtp` the plan has no MTP kernels to check)
- **THEN** each MTP boundary is within tolerance of the CPU reference and the draft token equals the reference's argmax

### Requirement: The accept kernel is checked exactly at temperature 0

`verify` SHALL run the accept kernel at temperature 0 on crafted rows covering every accepted count from 0 to k,
ties at the argmax, a stop token inside the accepted tokens and a budget that ends inside the round, and compare the
emitted tokens, count and advanced header with a host model of the rule.

#### Scenario: Tie at the argmax
- **WHEN** row 1's two greatest logits are equal at token ids 9 and 4, and draft 2 is 9
- **THEN** draft 2 is rejected and token 4 is emitted, as plain decode would choose

### Requirement: The accept kernel is checked in distribution above temperature 0

`verify` SHALL run the accept kernel at least 10^6 times at temperature above 0 on fixed rows whose softmax has eight
non-negligible tokens, with different RNG offsets, and test the first emitted token and the accepted count against
their exact distributions with a chi-squared test at the 0.001 level.

#### Scenario: A draft the target rarely picks
- **WHEN** draft 1 has target probability 0.05 at row 0
- **THEN** it is accepted in about 5% of runs, and the tokens emitted on rejection follow row 0 without draft 1

### Requirement: The device PLE hash is checked against the host

`verify` SHALL compare the device PLE rows with the host `PleHash` rows for every position of a recorded history that
contains EOS tokens, histories shorter than the n-gram order, and token ids at the vocabulary's ends.

#### Scenario: Short history
- **WHEN** the history holds one token
- **THEN** the device rows equal the host rows with EOS padding for both missing tokens

### Requirement: A verify pass is checked against plain decode

`verify` SHALL run a verify pass on real weights from a prefilled state and compare every row's logits bitwise with
plain steps from the same state, and the state selected after each accepted count with the state plain decode reaches.

#### Scenario: Every accepted count
- **WHEN** the check runs a five-row pass, selects the state for accepted counts 0 through 4 and applies the kept rows' logged updates
- **THEN** each GDN state, conv history and PLE conv history equals bitwise the state after j + 1 plain steps
  for accepted count j (the pending token, then the j kept drafts): one step for j = 0, five for j = 4

### Requirement: A drafter's round is checked against plain decode

A check on a checkpoint's weights SHALL run rounds whose drafts are the drafter's own, and rounds whose drafts are plain
decode's next j tokens and then a wrong one, for every j from 0 to k. The output SHALL equal plain decode's. After each round
the tapped rows and the cache entries of the committed positions SHALL equal, bit for bit, those of the same context
computed from plain decode's streams.

#### Scenario: Every accepted count
- **WHEN** the small checkpoint is checked with 4 drafts on a GB10
- **THEN** rounds that accept 0, 1, 2, 3 and 4 drafts occur, and output, taps and cache match

#### Scenario: A wrong tap
- **WHEN** a tap reads another layer's streams
- **THEN** the check fails

#### Scenario: A prompt in chunks
- **WHEN** a prompt of two whole chunks and 5 tokens is taken in, longer than the drafter's window
- **THEN** the cache equals the one computed from the chunks' own streams, for exactly the positions in the window

### Requirement: Speculative throughput is measured on the fleet prompts

`generate --mtp` SHALL be benchmarked on the fleet A/B prompts (the eight prompts of SHA-884's `bench.py`, two each of
code, math, prose and chat; 384 tokens, the baseline's `max_tokens`; temperature 0, thinking off)
on spark-5 with the GPU otherwise idle, beside the same prompts without `--mtp`, and the run SHALL be saved with the
command, host, CUDA version, commit, tok/s and acceptance.

#### Scenario: The done-when run
- **WHEN** the benchmark runs at k = 4
- **THEN** its record holds tok/s with and without MTP, mean emitted per round and per-position acceptance, beside the fleet engine's 51.6 tok/s

### Requirement: The fused MoE layer with a BF16 shared expert is checked

`verify` SHALL check the F9 layer with a BF16 shared expert against the host reference at M = 1 and, at each verify
width, every row bitwise against the M = 1 layer on the same row, as it checks the MXFP8 form.

#### Scenario: Width 5 against M = 1
- **WHEN** `verify` runs the BF16-shared F9 layer at width 5 on random experts and five rows
- **THEN** each row's output and activations equal the M = 1 layer's on that row bit for bit

### Requirement: The MTP prefill in groups is checked against the whole layer

The GPU checks SHALL compare the MTP layer's keys, values, raw index keys and compressed index keys after the MTP
prefill in groups with those of the whole layer run one position at a time, bit for bit, and the first round after them.
A control that skips a group SHALL differ.

#### Scenario: Prompt with a remainder
- **WHEN** the check runs over a prompt whose MTP positions are not a multiple of 8
- **THEN** all four caches and the first round's tokens are equal, and the control's caches are not

### Requirement: The MTP prefill in blocks and in groups is checked against one position at a time

The GPU checks SHALL compare the four caches after blocks, and after groups, with those after one position at a time
from the same target streams. The groups' SHALL be equal bit for bit. After blocks, no 128 BF16 values in a row SHALL
differ by 0.01 of the rms or more, and no FP8 value by more than one code step and 0.01 of the rms. A control that
moves the written rows by one position SHALL fail. `verify` SHALL check both new GEMMs against the f64 reference.

#### Scenario: A prompt in chunks
- **WHEN** the check runs over a prompt that went in as chunks
- **THEN** it reports each cache's largest difference and the first round's drafts from both prefills

#### Scenario: A row of mostly zeros
- **WHEN** the reference's written rows hold zeros
- **THEN** the rms counts them, and leaves out only the room past the rows

### Requirement: The caches compared after an MTP prefill hold exactly the rows its prompt writes

A P-token prompt writes P - 1 rows of keys and of values, min(P - 1, ring slots) raw index keys and floor((P - 1) /
compress ratio) compressed keys. In both caches compared, each of these rows SHALL hold a value that is not zero, every
value SHALL be finite, and every byte past the rows SHALL be zero.

#### Scenario: The same row missing from both
- **WHEN** a row the prompt must write is all zeros both in the reference and in the cache compared with it
- **THEN** the check fails

#### Scenario: A prompt of two tokens
- **WHEN** the check runs over a 2-token prompt
- **THEN** no compressed key is due, and that cache passes only if it is all zeros after both prefills

### Requirement: Acceptance after each MTP prefill is compared over the same text

The GPU checks SHALL decode greedily from one copy of the arena after each MTP prefill (blocks, groups, one position at a
time) and SHALL require the same tokens. They SHALL report the acceptance by draft position of each, and the groups' SHALL
equal that of one position at a time.

#### Scenario: Blocks move a cache value by a code
- **WHEN** the blocks' caches differ from one position at a time within the limits
- **THEN** the tokens are equal and the report shows both acceptances over them

### Requirement: The width-M GDN recurrence is checked for every accepted count

For each generated `gdn_recurrence_m<M>`, `verify` SHALL compare every output row bitwise with M chained `gdn_recurrence` launches. For every accepted count from 0 to M it
SHALL compare the state that the next launch stores, and the state `gdn_state_fold` stores, bitwise with the state after that many chained launches. The checks SHALL
run on random tokens and on the crafted inputs of the `gdn_recurrence` check. A failure SHALL name the kernel, the width and the row or count.

#### Scenario: One update too many
- **WHEN** a width-5 kernel applies four log entries when three tokens were accepted
- **THEN** the check fails and names the kernel, width 5 and accepted count 3

### Requirement: The log a recurrence pass leaves is checked for every accepted count

For every accepted count from 0 to M, `verify` SHALL compare the log that a `gdn_recurrence_m<M>` launch leaves after applying that many updates bitwise with the log
that a launch of the same tokens from the same state leaves with nothing to apply. A failure SHALL name the kernel, the width and the count.

#### Scenario: An old log kept
- **WHEN** a width-5 kernel writes its log only when no tokens were accepted
- **THEN** the check fails and names the kernel, width 5 and each accepted count from 1 to 5

### Requirement: The routers are timed on scores that do not tie

With `--bench`, `moe_router` and every `moe_router_m<M>` SHALL be timed on weights and activations whose logits differ, so the top-k works on as many
candidates as real scores give it.

#### Scenario: Width 8 router time
- **WHEN** `verify --bench --verify-rows 8` runs for Flash Next on a GB10
- **THEN** `moe_router_m8` is timed over rotated copies of random router weights, not zeros

### Requirement: Drafts scored with the copy are checked against the copy

When the plan scores MTP drafts with the 4-bit copy of `lm_head`, `verify`'s check of the MTP layer SHALL hold the
draft's scores to the product with the copy as the host quantizes it from the checkpoint. The draft token SHALL be that
product's argmax or within a near-tie of it, as with the full head.

#### Scenario: Flash Next with the copy
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --mtp 4 --draft-head` runs the MTP check on the checkpoint
- **THEN** the draft's scores are within tolerance of the copy's product

### Requirement: A change of draft head is measured against the head it replaces

The fleet A/B benchmark of `generate --mtp` SHALL be run with the 4-bit draft head and with the full one in one session,
the two alternating, before either is the default.

#### Scenario: Two draft heads
- **WHEN** the 4-bit draft head is compared with the full one at k = 4
- **THEN** the record holds tok/s, tokens per round and per-position acceptance for both

### Requirement: A prompt chunk repeats exactly when the experts' rows are added in a fixed order

A GPU test SHALL run the same prompt chunk repeatedly on a random model with its routed experts on, in the atomic and in the ordered combine mode. In the ordered mode every run SHALL leave the same bits in the logits, the decode state, the position and the token history. For runs that differ, the test SHALL print the first MoE stage whose rows differ and whether its input already did. The engine SHALL use the atomic mode unless a caller picks the other.

#### Scenario: Fixed order
- **WHEN** prompts of 100, 1,024 and 4,096 tokens run ten times each in the ordered mode, captured as a graph and launched stage by stage
- **THEN** every run leaves the bits that the first one did

#### Scenario: Order of finishing
- **WHEN** a run in the atomic mode leaves other bits than the first
- **THEN** the test prints the first MoE stage whose input or output rows differ, and does not fail

### Requirement: MXFP8 output forms are checked byte for byte

`verify` SHALL run `gdn_prefill_mx8`, `hc_prefill_up_mx8` and `qsa_prefill_attention_mx8` on the chunks it checks their BF16 forms on, splits included, and compare every value and scale with the host quantizer's of the BF16 form's own output. Any byte that differs, any byte written past the chunk, and any different state SHALL fail the form's row. With `--bench` each form SHALL have a row of its own.

#### Scenario: A neighbour's scale
- **WHEN** a form writes the scale of the block beside its own
- **THEN** its row fails with the number of differing bytes

#### Scenario: A row past the chunk
- **WHEN** a form stores the token after the chunk's last
- **THEN** its row fails

#### Scenario: Flash Next at 16,384 tokens on GB10
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next on spark-5
- **THEN** the three forms pass with no byte different, and each has a time

### Requirement: The merged quantizer is checked against the separate ones

The layer check SHALL compare both outputs of `quant_mx8_fp4_rows_gate` with those of `quant_mx8_rows` and `quant_fp4_rows` on edge values and random finite bit patterns, for a token count that is not a multiple of 8. Any difference, and any byte written past the last token, SHALL fail its row.

#### Scenario: Another scale for the routed experts
- **WHEN** the merged quantizer uses twice the routed experts' `input_scale`
- **THEN** its row fails and gives the number of NVFP4 bytes that differ

### Requirement: A second verify pass is checked after every accepted count

For every accepted count, `verify` SHALL run a second verify pass on real weights straight after the first pass's select, and compare its rows'
logits, and the state selected after it, bitwise with plain decode. A control that skips the kept rows' updates SHALL differ.

#### Scenario: The second pass applies the first one's updates
- **WHEN** the first pass keeps 3 rows and a second five-row pass runs from the next position
- **THEN** each of its rows' logits equal bitwise the matching plain step's

#### Scenario: A lost count
- **WHEN** the count of kept rows is set to 0 before the second pass
- **THEN** the second pass's logits differ from plain decode's, so the check can see updates that were not applied

### Requirement: The chunk PLE row copy is checked against the host

`verify` SHALL compare the PLE rows a prompt chunk copies from a resident table with the host `PleHash` rows in the
host gather's layout, byte for byte, for a recorded history holding EOS tokens and the vocabulary's end ids, a chunk
that starts after earlier positions, one token, and a whole planned chunk from a nonzero position.

#### Scenario: A chunk after earlier positions
- **WHEN** a chunk of 9 tokens starts at position 17, three positions before an EOS
- **THEN** each token's rows hash the ids before the chunk and stop at the EOS, as the host's do

### Requirement: A drafter's scores are recorded at every output position

A recording run SHALL decode a prompt greedily with plain decode and, before each output token after the first, run the drafter's block from the pending
token. For each such position it SHALL save the drafts, how many of them in a row equal the tokens plain decode goes on to emit, every candidate's
selector score at each draft position, highest first, and which of those scores is the draft's. A count that the output's end cut short SHALL be marked as cut off.

#### Scenario: The fleet prompts
- **WHEN** the run records the 8 short fleet prompts at 7 drafts from a block of 8, with 384 output tokens each
- **THEN** each prompt has 383 records of 7 drafts and 7 rows of 16 scores, and its output equals plain decode's

#### Scenario: The records are a round's drafts
- **WHEN** rounds with the same drafts and block start at positions that were recorded
- **THEN** the drafts of each round equal the recorded ones and the tokens it emits equal the recorded output's, for the small checkpoint on a GB10

#### Scenario: A last round with a wrong token
- **WHEN** one token of the budget is left and the round emits another token than the recorded output's
- **THEN** the comparison fails and names the position

#### Scenario: The end of the output
- **WHEN** a position is 3 tokens before the end of the output and its first 3 drafts all agree
- **THEN** its record says 3 and that it is cut off

#### Scenario: A near tie
- **WHEN** the drafter drafts the candidate whose reference score is second by 0.00008
- **THEN** the record says that the draft's score is the second one

### Requirement: Recorded scores are the drafter's own

The recorded scores SHALL be computed from the candidates, logits and hidden states that the drafter's kernels left on the device. The recording run SHALL
fail, naming the position, if a draft is not the choice those scores give, within the tolerance of the drafter's selection check, or if a draft's hidden states are
not the selector's projection of that draft's row of the block's output, within 1/64 of the row's largest value.

#### Scenario: A wrong score
- **WHEN** a recorded score is computed from another row's hidden states, whether or not the same candidate still scores highest
- **THEN** the run fails and names the position

### Requirement: A route chunk of any length is the file's tokens in order, repeated

A chunk of T tokens built from a route file, at any T and from a file of any length, SHALL be the file's first T tokens, followed by its first tokens again from the start until there are T, and its rows SHALL count the repeated tokens.

#### Scenario: Files shorter and longer than a chunk
- **WHEN** a route file holds 4,095 tokens, or 16,385
- **THEN** the 4K chunk of the first is its 4,095 tokens and then its token 0, reported as one repeat, and the 16K chunk of the second is its first 16,384 tokens

### Requirement: A route file is checked whole before any expert weights are generated

`verify` SHALL refuse a route file that gives one token the same expert in two slots, or whose routing weight is not finite, when it reads the file and before it generates any expert weights, naming the file, the token and the slot.

#### Scenario: A repeated expert past the first chunk
- **WHEN** token 4,500 of a 5,000-token route file names one expert in two slots, or has a routing weight that is NaN or infinite
- **THEN** `verify` fails naming the token and slot when it parses the file, before any expert weights are generated, although the 4K chunk would not reach that token

### Requirement: A gate_up block of scale zero follows the quantizer's underflow rule

The quantizer stores scale byte 0 only for a block whose scale, amax / 6 / `input_scale`, is at most 2^-10, and writes zero codes there. In a block of scale byte 0 the `gate_up` check SHALL fail any nonzero code, and SHALL compare a reference value with 6 x 2^-10 x `input_scale`, the largest such a block holds.

#### Scenario: Blocks of scale zero
- **WHEN** at `input_scale` 1 a block of [0.012, 0, ...] is stored with scale byte 0 and code 7, and a block of [0.003, 0, ...] with scale byte 0 and zero codes, as the quantizer stores it
- **THEN** the first fails, whatever columns are checked, even when code 7 is in a column that is not checked, and the second passes

### Requirement: Draft confidences are checked against f64

`verify --drafter` SHALL compare every confidence the selector writes with an f64 reference, within 1/64, including rows with tied scores and rows whose best
score is far above the rest. Entries past the drafts asked for SHALL be checked to be unwritten.

#### Scenario: A sum that includes the draft
- **WHEN** the kernel's sum over the other candidates also counts the draft itself
- **THEN** the check fails

### Requirement: Rounds of changing counts are checked against plain decode

A check on a checkpoint's weights SHALL run rounds of 2, 4, 6 and 7 drafts in every order of two, each after a round that accepted none, some and all of its drafts.
Before each pass the rows past its width SHALL hold NaN or an invalid token in every per-row buffer it shares with the other counts. Output, tapped
rows and the drafter's cache SHALL equal plain decode's as in a round of one count.

#### Scenario: A wide round after a narrow one
- **WHEN** the small checkpoint is checked on a GB10 and a 7-draft round follows a 2-draft round that accepted 1
- **THEN** its output, taps and cache match plain decode's

#### Scenario: A stale row is read
- **WHEN** a pass reads a row past its width
- **THEN** the check fails

### Requirement: The cost of choosing a count each round is measured

A run on the real checkpoints SHALL time rounds of 7 drafts replayed in batches against rounds of 7 drafts with the host's read after each, alternating on the same
prompts, and rounds held at each of 2, 4, 6 and 7 drafts with the read. All SHALL emit plain decode's tokens. The added time a round SHALL be reported.

#### Scenario: The first measurement
- **WHEN** the run finishes on spark-5 with neither the GPU nor the CPU shared
- **THEN** its record holds the added ms a round and the mean round time at each of the four counts

### Requirement: A recording names the head that scored it

Each prompt's record SHALL name the head that scored the drafts, the 4-bit copy or the full head.

#### Scenario: The full head
- **WHEN** the same prompt is recorded with the 4-bit copy and with the full head
- **THEN** the two records differ in the head they name

### Requirement: Tiled mixers equal the row mixer bit for bit

For a plan with the one pass, `verify` SHALL run the mixer with tiled input, tiled output and both, at every length of the mixer checks, as a first, a combining and a final mixer. It SHALL compare every output with the row mixer's, which the f64 checks cover. Any bit that differs, and any changed value outside the chunk's own tokens, SHALL fail the row. `hc_prefill_repack`, and the step order of `hc_prefill_unpack`, SHALL be compared with the original weights bitwise.

#### Scenario: Flash Next at 16K
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next on a GB10
- **THEN** the tiled rows pass at every length with 0 values different

#### Scenario: A padded row written
- **WHEN** a kernel also writes the tile's rows past a 100-token chunk
- **THEN** its row fails

### Requirement: Mixers that store once equal mixers that store twice

For a plan with the one pass, `verify` SHALL run two mixers in a row, once with both storing the combined streams and once with only the second storing them, at every length of the mixer checks and in the stream layouts a chunk uses. The first SHALL run as a first and as a combining mixer, and both outputs, BF16 and the planned MXFP8, SHALL be compared. Any bit that differs, and any changed value outside the chunk's own tokens, SHALL fail the row.

#### Scenario: Flash Next at 16K
- **WHEN** `verify --prefill-tokens 16384` runs for Flash Next on a GB10
- **THEN** the pair rows pass at every length with 0 values different

#### Scenario: The held output is left out
- **WHEN** the second mixer does not add the output that was pending at the first
- **THEN** the pair row fails

### Requirement: A layer's two mixers are timed as a pair

With `--bench`, for a plan with the one pass, `verify` SHALL time a layer's two mixers at the planned tokens, each pair on an idle stream after an L2 eviction: once with the streams stored by the second only, as a chunk runs them, and once with both storing them.

#### Scenario: Flash Next at 16,384 tokens
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next
- **THEN** it prints one time for two mixers that store their streams once and one for two that store them twice
