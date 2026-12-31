<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# Op catalog: what the planner supports and how an op class is added

Last checked: 2026-12-02 (sparkforge `bcc88bb`). Labels and source names are defined in [README.md](README.md);
hardware numbers are in [gb10.md](gb10.md). How the three shipped models were brought in is in
[model-history.md](model-history.md).

Everything on this page is **code** unless a line says otherwise: it describes what sparkforge's source does at
`bcc88bb`, with the file named, not how fast it runs. Speeds live in the playbooks and in `docs/kernels.md`.

## The pipeline an op class passes through

`config.json` → `ModelSpec` (`src/config.rs`) → `Plan` (`src/plan.rs`) → kernel manifest and CUDA source
(`src/codegen.rs`) → NVRTC for `sm_121a` (`src/runtime.rs`) → `verify` against an f64 reference (`src/verify.rs`) →
a decode runtime (`src/forward.rs` for dense models, `src/engine/` for Flash Next).

- **An op class** is one distinct kernel's worth of decode work: every instance has the same shape and format, so one
  generated kernel serves all of them (code: `src/plan.rs`, `OpClass`). Its `kind` is `gemv`, `elementwise`,
  `recurrence`, `attention`, `gather` or `select`, and its bytes count toward a budget group (`hyperconnection`,
  `gdn_projections`, `routed_experts`, ...; `plan.rs`, `group_of`). Only hybrid plans list op classes in `ops`;
  dense plans carry their linears, GEMVs, GEMMs and attention directly (code: `plan.rs`, `build`).
- **Every manifest entry is `generated` or `planned`.** A `generated` entry has CUDA source in `model.cu`, is loaded by
  the runtime and must be checked by `verify`. A `planned` entry keeps its launch shape but has no source, is never
  loaded, and `verify` lists it as skipped (code: `src/codegen.rs`, `KernelEntry::status`; spec `kernel-codegen`,
  "Kernel status separates generated code from planned work", "Planned entries have no code and do not run").
- **Most kernels are generated only when their shape preconditions hold.** For most op classes the planner returns
  `None` (or leaves a GEMV `planned`) for a shape whose kernel would fail a `static_assert` or a GB10 limit. That is not
  a guarantee: dense RMSNorm has no such check, so a hidden size that is not a multiple of 256 (2,688, say) still plans
  and then fails to compile (see "RMSNorm" below; code: `plan.rs`, `plan_norm`). Treat a clean plan for a new shape as
  a claim to check with `emit` and a compile, not as proof. The preconditions below come from the planner checks and
  the templates' `static_assert`s.
- **Every kernel dimension is a `constexpr`** filled into a template (`fill` replaces `@NAME@` placeholders), so NVRTC
  unrolls per shape (code: `src/codegen.rs`, module doc and `fill`). The manifest's cache key hashes the source; a
  hybrid's key also hashes the plan JSON.

## What the config parser accepts

Model families with a shipped config and GB10 `verify` coverage (code: `src/gaps.rs`, `SUPPORTED_MODEL_TYPES`,
`SUPPORTED_ARCHITECTURES`):

| family | `model_type` / architecture | parser path | shipped config |
|---|---|---|---|
| Llama 3.1 8B | `llama` / `LlamaForCausalLM` | dense | `configs/llama-3.1-8b.json` |
| Qwen3-30B-A3B | `qwen3_moe` / `Qwen3MoeForCausalLM` | dense with MoE | `configs/qwen3-30b-a3b.json` |
| Qwen3.8 Flash Next | `qwen4_exp`, `qwen4_exp_text` / `Qwen4ExpForConditionalGeneration` | hybrid | `configs/qwen3.8-flash-next-nvfp4.json` |

- **The dense path accepts any `model_type`.** An unknown family still parses if its keys are Llama-shaped; `gaps` then
  reports it as `unknown_family`, because nothing has checked that the planner's math is that family's (code:
  `src/gaps.rs`, `report`). `configs/inkling-2-mini.json` is the shipped example of an unsupported family: it parses,
  and `gaps` lists 27 blocking records for it (code: `sparkforge gaps` output at `bcc88bb`, run on a host without a
  GPU, 2026-12-02).
- **The hybrid path** is taken by `model_type` `qwen4_exp` or `qwen4_exp_text`, or, without a `model_type`, by an
  architecture starting `Qwen4Exp` (code: `config.rs`, `is_qwen4_config`). Any other config with a
  `linear_attention` layer is rejected (`linear_attention_error`).
- **Multimodal configs** are read from `text_config`; the top level supplies only `quantization_config` and
  `architectures`, and the two levels must agree on them (code: `config.rs`, `text_config`).
- **Dense defaults:** `head_dim` = hidden / heads, `intermediate_size` = 4 × hidden, `max_position_embeddings` = 8192,
  `rope_theta` = 10,000, `rms_norm_eps` = 1e-6, `num_key_value_heads` = heads (code: `config.rs`, `from_json`,
  `default_eps`).
- **MoE** is detected when `num_experts` (alias `num_local_experts`, `n_routed_experts`) is above 1 with
  `num_experts_per_tok`. The expert width is `moe_intermediate_size`, else `intermediate_size`; the shared width is
  `shared_expert_intermediate_size`, else `n_shared_experts` × expert width. `norm_topk_prob` defaults to true for
  Mixtral, for `qwen3_next` and for the hybrid, and false otherwise (code: `config.rs`, `from_json`, `Moe`).

### Weight formats

| `quantization_config` | format | bytes per weight | decode kernel | source |
|---|---|---|---|---|
| none | `Bf16` | 2 | BF16 GEMV | `config.rs`, `detect_format` |
| `quant_method` `nvfp4`, or `modelopt` with `quant_algo` `NVFP4` | `Nvfp4` (E2M1 + E4M3 per 16 + F32 global) | 0.5625 | NVFP4 GEMV | same |
| `modelopt` `MIXED_PRECISION` with a `quantized_layers` map | per module: `NVFP4`, `W4A16_NVFP4` (`Nvfp4WeightOnly`), `MXFP8` (E4M3 + UE8M0 per 32); unlisted modules BF16 | per module | per module | `config.rs`, `layer_format` |
| `gptq` or `awq`, 4 bits, positive `group_size` | `W4A16 { group }` | 0.5 + 2 / group | **none**: the GEMV stays `planned` (SHA-748) | `config.rs`; `codegen.rs`, `generate` |
| `--format bf16|w4a16|nvfp4` on the command line | replaces detection, including a mixed map | | | `config.rs`, `from_json` |

- **Mixed precision is accepted only on the hybrid path**; a dense config that declares it is rejected, because dense
  planning reads one format for every weight (code: `config.rs`, `DENSE_MIXED_UNSUPPORTED`).
- **Group sizes are fixed by the scheme:** 16 for the NVFP4 schemes and 32 for MXFP8; any other `group_size` is
  rejected (code: `config.rs`, `layer_format`).
- **Quantized HyperConnection weights are rejected** (they are planned as BF16), and with one MTP layer, two map
  entries for the same MTP module must agree (code: `config.rs`, `hybrid_format_errors`).

### Rejected and flagged features

Rejected (parsing fails, and `gaps` records each as `rejected`; code: `config.rs` and `src/gaps.rs`, `report`):

- MLA attention (`kv_lora_rank`), heads not divisible by KV heads, or zero heads;
- `rope_scaling` (or `rope_parameters`) of any type but `default` and `llama3`;
- on the dense path, `partial_rotary_factor` other than 1 (the dense RoPE rotates the whole head);
- unknown `quantization_config` schemes, a top-level and nested `quantization_config` that differ;
- on the hybrid path: a missing or non-positive qwen4_exp field, `layer_types` not matching `num_hidden_layers` or
  `full_attention_interval`, a layer type other than `linear_attention` or `full_attention`, `mrope_section` not
  covering the rotated dims, more or fewer than one entry in `ple_layer_ids`, more than one MTP layer,
  `output_gate_type` other than `sigmoid`, an `ngram_size` below 2, and a PLE width that doesn't divide into its heads
  (code: `config.rs`, `hybrid_errors`).

Flagged (parsing succeeds, the plan carries a note, `gaps` records `flagged`; dense path only; code: `plan.rs`,
`QK_NORM_NOTE`, `QKV_BIAS_NOTE`; `config.rs`, `has_qk_norm`, `default_qkv_bias`):

- **q/k per-head RMSNorm**, set for any `Qwen3*` architecture or `qwen3*` model type. No dense kernel applies it, so
  dense decode output would be wrong. This is why Qwen3-30B-A3B has verified kernels but no dense decode step: the
  dense step refuses a model with q/k norm, MoE layers or non-BF16 weights (code: `src/reference.rs`,
  `require_dense`).
- **q/k/v projection bias**, set by `attention_bias: true` or a `Qwen2*` architecture. Not generated either.

## `sparkforge gaps`: the first task list

`sparkforge gaps <config>` lists every reason a config can't be planned, not only the first one parsing stops at, and
every config key the parser doesn't read (code: `src/gaps.rs`). The onboarding harness turns it into the agents' first
tasks. Each record has a kind, a dotted path, the value and a reason:

| kind | blocks planning | meaning |
|---|---|---|
| `unknown_family` | yes | no shipped config covers this `model_type` (or architecture) |
| `rejected` | yes | a feature or value ordinary parsing refuses |
| `unread` | yes | a key the parser doesn't read and that isn't on the decode-neutral list |
| `flagged` | no | accepted, but not generated (the plan notes above) |
| `out_of_scope` | no | `vision_config`, reported once |

- **Unread keys come from the parser's own structs** (`serde_ignored` over `RawConfig` and `RawHybrid`), so the list
  can't drift from what the parser reads (code: `config.rs`, `ignored_paths`). Keys ending `_token_id` and the nine
  keys in `DECODE_NEUTRAL` (dtype metadata, training-only keys, `use_cache`, `language_model_only`) are skipped.
  `gaps.rs` says anything that could change the math belongs in the parser, read or rejected, never on that list.
- **The command exits 0 whatever it finds** (code: observed for all four shipped configs at `bcc88bb`); read
  `blocking` from the records, or from the JSON that `--json <path>` writes.

Output for the shipped Flash Next config before SHA-946 (code: `sparkforge gaps` at `bcc88bb` on a host without a
GPU, 2026-12-02; three of the seven `unread` lines kept, each line shortened after the value):

```
$ sparkforge gaps configs/qwen3.8-flash-next-nvfp4.json
configs/qwen3.8-flash-next-nvfp4.json: family "qwen4_exp_text" (supported), parses
  blocking unread         text_config.hidden_act = "silu": sparkforge's config parser doesn't read this key, ...
  blocking unread         text_config.mamba_ssm_dtype = "float32": sparkforge's config parser doesn't read ...
  blocking unread         text_config.mtp.rope_theta = 10000000: sparkforge's config parser doesn't read ...
  info     out_of_scope   vision_config = {"deepstack_visual_indexes":[],"depth":27,...: the vision tower: ...
```

Even a supported family with GB10-verified kernels had blocking `unread` records: the parser assumed SiLU and an FP32
recurrent state rather than reading `hidden_act` and `mamba_ssm_dtype`. SHA-946 settled all seven by reading each and
rejecting any value the kernels don't implement, so the same command now prints only the `vision_config` line (code:
SHA-946 branch, 2026-12-30). Llama 3.1 8B reports `no gaps`; Qwen3-30B-A3B reports one `info flagged` record for q/k
norm (2026-12-02 runs). An agent should treat each `unread` record as a
question to settle (read it, reject it, or argue it decode-neutral in the parser), not as noise.

A gap fix that adds a RoPE scheme (a new `rope_type`, a partial rotary factor on the dense path) adds the scheme's
case to `tools/golden/rope_transformers.py`, regenerates `tests/golden/rope_transformers.json` with transformers, and
compares sparkforge's frequencies and angles with it in `tests/rope_golden.rs`. `verify` builds its reference from
the generator's own frequencies, so without that test it only checks the formula against itself.

## The op classes

Each entry gives what the class computes, the config keys that select it, the weight formats it takes, the kernels it
emits, the `verify` row that covers them, and the shape preconditions for the kernel to be generated. Kernel names are
manifest entry names; `gemv_<linear>` means one kernel per linear.

### Dense layer kernels (Llama-shaped models, dense or MoE)

**RMSNorm.** `rmsnorm`: one CTA per row, 16-byte loads; rounds like HF transformers in BF16 (spec `kernel-codegen`,
"RMSNorm and the residual add round like HF transformers").
- Keys: `hidden_size`, `rms_norm_eps`. Formats: BF16 weight. Verify row: `rmsnorm` (4 rows).
- Preconditions: hidden = threads × iters × 8 with threads a multiple of 32 (`static_assert`), so hidden must be a
  multiple of 256. No planner check refuses another hidden first: `plan_norm` falls back to 32 threads and the
  template then fails to compile (code: `plan.rs`, `plan_norm`; `codegen.rs`, `RMSNORM`).

**RoPE and KV append.** `rope_kv_append`: NeoX half-split RoPE on q and k in the fused qkv buffer, then the K/V cache
append at the device-side position. Inverse frequencies are a host-computed `__constant__` table in HF's f32 formula,
with Llama 3 scaling when configured (code: `codegen.rs`, `ROPE_KV`, `rope_inv_freq`).
- Keys: `rope_theta` (or `rope_parameters.rope_theta`), `rope_scaling` type `llama3`, `head_dim`, heads, KV heads.
- Verify row: `rope_kv_append` at positions 1, 4,095, 32,767 and `max_position_embeddings` − 1 (spec
  `gpu-verification`, "Each generated kernel is exercised where it is most likely to break").
- Precision: the angle's sine and cosine are computed in double, because the fast-math `__sincosf` gave an error of 0.55 at position 131,071
  (code: recorded in `docs/kernels.md` Part 3, `rope_kv_append`; measured in PR #1).

**Dense decode attention.** `attn_decode_split` + `attn_decode_combine`: GQA flash-decoding. One CTA per (KV head,
split) serves every query head of its group, so each K/V row is read once per split (code: `codegen.rs`, `ATTN`).
- Keys: heads, KV heads, `head_dim`; the planned context (`--ctx`) sizes the splits: kv_heads × splits ≥ 2 × 48 SMs,
  each split at least 256 positions (code: `plan.rs`, `plan_attn`).
- Verify row: `attn_decode (split+combine)`, one row for both kernels, at lengths 1, 37, 1,000 and the planned
  context (spec `gpu-verification`).
- Preconditions: `head_dim` a multiple of 32 (`static_assert`; the planner adds a note otherwise).

**BF16 GEMV.** `gemv_<linear>` for `qkv_proj` (q, k, v rows fused), `o_proj`, `gate_up_proj` (gate then up rows),
`down_proj`, `lm_head`, and for MoE models `router` and the per-expert `expert_gate_up`, `expert_down`,
`shared_gate_up`, `shared_down`. `y = W x` with 8 warps per block, 1, 2 or 4 rows per warp chosen to give at least
4 blocks per SM, the BF16 activation staged in shared memory, evict-first weight loads (code: `plan.rs`, `linears`,
`plan_gemv`; `codegen.rs`, `GEMV`).
- Keys: `hidden_size`, `intermediate_size`, heads, `head_dim`, `vocab_size`, `tie_word_embeddings` (a tied head is the
  embedding matrix).
- Formats: BF16. A dense GEMV is generated only when the model's format is BF16, or for `lm_head` and `router`, which
  are BF16 unless a format map says otherwise (code: `codegen.rs`, `generate`; spec `kernel-codegen`, "MXFP8 weights
  never reach the BF16 GEMV").
- Verify row: `gemv_<linear>`, random BF16 against an f64 dot; `--bench` rotates at least 3 × L2 of weight copies.
- Preconditions: K a multiple of 8 (16-byte loads), and 2 × K bytes of staged activation within the 101,376 B
  per-block limit; otherwise `planned` with a note (code: `plan.rs`, `build`; spec `kernel-codegen`, "Shape too wide
  to stage": K = 65,536 is planned).

**Elementwise and token kernels.** `silu_mul` (SwiGLU on the fused gate/up output), `residual_add` (in place, summed
in f32), `embed_gather` (the token's row), `argmax_advance` (greedy token, lowest index on ties, NaN never wins; it
records the token and advances the device position, so one CUDA Graph replays every step) (code: `codegen.rs`,
`SILU_MUL`, `RESIDUAL_ADD`, `EMBED`, `ARGMAX`).
- Verify rows: `silu_mul`, `residual_add`, `embed_gather` (bitwise rows), `argmax_advance` (planted ties and NaNs).
- Preconditions: widths a multiple of 8 (`static_assert`s).

**Dense decode step.** Not a kernel but a check: row `decode step` runs two random layers through the dense runtime
(`src/forward.rs`, one CUDA Graph per step) and diffs every layer boundary against `reference::decode_step`, the CPU
f64 reference that rounds where HF transformers rounds in BF16 (code: `verify.rs`, `decode_step`, `STEP_LAYERS`;
`src/reference.rs`). It runs only for models `require_dense` accepts: no MoE, no hybrid layers, no q/k norm or bias,
BF16 throughout. Today that is Llama 3.1 8B.

### Dense prefill kernels

**BF16 prefill GEMM.** `gemm_<linear>`: C = A · Wᵀ with `mma.sync m16n8k16`, a `cp.async` pipeline into shared memory
padded 16 bytes per row, `ldmatrix`, 64 × 64 or 64 × 32 warp tiles. The tile is a legal-configuration search over BM
{64, 128}, BN {64, 128, 256}, BK {32, 64} and 2–4 stages, scored on wave efficiency, padding, tile intensity and
pipeline depth; tiles walk M down each weight tile when the activations fit in L2 (code: `plan.rs`,
`plan_gemm_where`, `l2_group_n`; `codegen.rs`, `GEMM`).
- Formats: BF16, and MXFP8 through its own template (`GEMM_MX8`, K a multiple of 128 and N of 8, SHA-776). NVFP4 linears that
  are not routed experts stay `planned`.
- MoE models get `gemm_expert_*` tiles sized for the average tokens per expert, generated as ordinary BF16 GEMMs; a
  routed, grouped MoE prefill GEMM does not exist (code: `plan.rs`, `build`; `docs/kernels.md` Part 3, SHA-777).
- `lm_head` runs once at prefill, for the last prompt position, as the decode GEMV (spec `kernel-planning`).
- Verify row: `gemm_<linear>` at the planned and a ragged prompt length.
- Preconditions: a BK that divides K, preferring a BN that divides N; only a tile whose BN divides N is generated. No
  legal BK gives a plan note naming the missing K-tail GEMM (code: `plan.rs`, `plan_gemms`; SHA-830 for any K % 8).

**Prefill attention.** `attn_prefill` (FlashAttention-2 style on `mma.sync`, online softmax in exp2, K/V streamed from
the decode cache) and `v_nonfinite` (flags a non-finite V value first, since a masked 0 × NaN is NaN) (code:
`codegen.rs`, `ATTN_PREFILL`; `plan.rs`, `plan_prefill_attn`).
- Verify rows: `attn_prefill`, `v_nonfinite`, and `prefill step` (prefill matches token-by-token decode).
- Preconditions: `head_dim` a multiple of 16, heads a multiple of KV heads, and a tile within shared memory, threads
  and an estimated 255 registers. Hybrid plans have no dense prefill attention.

### Quantized GEMVs (both paths)

**NVFP4 GEMV, dense and grouped.** `gemv_<linear>` from the `GEMV_FP4` template: BF16 activations against E2M1
weights (W4A16), one 64-row N tile per warp, 8 warps per block, f32 accumulation, no shared memory. K is split until
about 20 warps per SM stream weights (capped at one wave), and the last split to finish each tile sums the partials in
a fixed order in the same launch, so results replay bitwise. A routed-expert linear is one grouped launch for all
active experts, with expert ids read from device memory (code: `plan.rs`, `plan_gemv_fp4`, `FP4_WARPS_PER_SM`;
`codegen.rs`, `GEMV_FP4`, `FP4_HELPERS`).
- Formats: `Nvfp4` and `Nvfp4WeightOnly`. Weights are repacked at load into FlashInfer's SM12x tile layout, checked
  byte for byte against `tests/golden/fp4_pack_flashinfer_db23734.json` (code: `src/repack.rs`).
- Fused rows keep their own global scales as row segments: q, k, v for `qkv_proj`, gate and up for gate/up; a grouped
  GEMV indexes the loader's `[E, 3]` (gate, up, down) scale table (code: `plan.rs`, `fp4_segments`).
- Verify row: `gemv_<linear>`, checkpoint-format random inputs including zero and subnormal scales, distinct segment
  scales, unordered expert ids, and a double launch over a NaN sentinel compared bitwise (code: `verify.rs`,
  `fp4_gemv`; `src/fp4.rs`, whose f64 reference never reads the repacked bytes).
- Preconditions: N a multiple of 64 and K a multiple of 16 (`fp4_tiles`, `static_assert`); otherwise `planned`.
- Planning limit: an NVFP4 member never joins a fused stack (its global scale would need a row segment of its own), so
  NVFP4 GDN or QSA input projections stay separate GEMVs (code: `plan.rs`, `hybrid_linears_noted`).

**MXFP8 GEMV.** `gemv_<linear>` from the `GEMV_MX8` template: BF16 activations against E4M3 weights with a UE8M0
scale per 32 (W8A16), read in the checkpoint's row-major layout as stored. One output row per warp, 8 warps per block,
the activation staged in shared memory (code: `plan.rs`, `plan_gemv_mx8`, `mx8_rows`; `codegen.rs`, `GEMV_MX8`,
`MX8_HELPERS`).
- Each block scale is split between the weights and the 16-element sums, and a chunk whose f32 sum overflows, cancels
  badly or goes subnormal is redone in f64, so nothing flushes or overflows early under `--use_fast_math` (spec
  `kernel-codegen`, "MXFP8 block scales are applied where f32 cannot overflow or flush early").
- Projections that read the same input fuse into one GEMV over stacked rows when every member is BF16 or MXFP8 in every
  layer: Flash Next's `gdn_in_proj` (q, k, v, z, a, b; N 16,480) and `qsa_in_proj` (q with its gate, k, v, indexer;
  N 13,952). Members that differ in format in some layer are planned separately, and a class whose format varies by
  layer becomes one op class per format with a suffix such as `_bf16` (code: `plan.rs`, `hybrid_linears_noted`,
  `class_linears`).
- Verify row: `gemv_<linear>` against `src/mx8.rs`, with edge scale bytes 0x00 and 0x01, a BF16-max overflow row and
  exact-value probes; `--bench` rotates at least 8 copies and 3 × L2 and uses scale bytes 121–128 (`mx8::bench_scales`)
  because all-zero scales timed a rare path (PR #31, see below).
- Preconditions: K a multiple of 32 and one matrix (no grouped MXFP8 GEMV exists, so MXFP8 routed experts are not
  generated), and 2 × K bytes of staged activation within the per-block limit; otherwise `planned`.

### MoE

**Router.** `moe_router`: the BF16 router GEMV, one warp per expert, then the last CTA ranks logits by a 64-bit key
(an exact tie goes to the lower expert id) and writes the top-k ids in rank order with their softmax weights,
renormalized over the selection when `norm_topk_prob` holds (code: `plan.rs`, `plan_moe_router`; `codegen.rs`,
`MOE_ROUTER`; CPU reference `src/moe.rs`, `route`).
- Keys: `num_experts`, `num_experts_per_tok`, `norm_topk_prob`. Format: BF16.
- Verify row: `moe_router`, exact top-k, launches over sentinels with the counter reset.
- Preconditions: router N = `num_experts`, hidden a multiple of 8, 2–1,024 experts, top-k 1–32, and its shared
  memory (2 × hidden dynamic plus 8 × experts and scratch static) within 48 KiB static and the per-block limit;
  otherwise no router (with a plan note only when shared memory doesn't fit), and then no layer either.

**MoE layer.** After the router, one of three paths (code: `plan.rs`, `MoePath`, `plan_moe_layer`; `codegen.rs`,
`moe_layer_kernels`). Verify row: `moe layer`, one row for the path's kernels, with case `BF16 fused`, `composed` or
`F9 mixed` (code: `verify.rs`, `moe_layer`).

| path | when | kernels after `moe_router` | launches |
|---|---|---|---|
| `Bf16Fused` | BF16 routed experts, no shared expert, hidden and expert width multiples of 8 | `moe_gate_up` (grouped gate/up with SiLU), `moe_down` (grouped down with the weighted combine) | 3 |
| `MixedFused` (F9) | grouped NVFP4 routed experts, MXFP8 shared expert of the same width, a BF16 one-row shared gate, hidden and width multiples of 64, 2 × max(hidden, width) bytes within the per-block limit | `moe_mixed_gate_up`, `moe_mixed_down` | 3 |
| `Composed` | the same mix when the width or hidden is not whole 64-row tiles | the four GEMVs, `silu_mul` over every slot, `moe_combine` | 7 |

- Any other mix gets no layer plan. Qwen3-30B-A3B with `--format nvfp4` (NVFP4 experts, no shared expert) is the
  shipped case: its router and grouped NVFP4 GEMVs are generated and checked, but no combine kernel exists (code:
  `sparkforge emit configs/qwen3-30b-a3b.json --format nvfp4` at `bcc88bb` lists no MoE layer kernel).
- The shared expert's one-row gate has no kernel of its own: `moe_combine` and F9's kernels compute its dot, so
  `shared_expert_gate` stays a `planned` entry. On Flash Next the standalone grouped and shared GEMVs are still
  generated and checked beside F9 (code: `codegen.rs`, `MOE_COMBINE`, `MOE_MIXED`; `sparkforge emit
  configs/qwen3.8-flash-next-nvfp4.json` at `bcc88bb`).
- The Flash Next step runtime binds only the `MixedFused` path (code: `src/engine/binding.rs`, which fails without it).

### Hybrid (`qwen4_exp`) op classes

The hybrid planner reads a layer schedule from `layer_types` (Flash Next: 36 Gated DeltaNet and 12 sparse-attention
layers), 97 HyperConnection mixers per token (two per layer plus a final one), one PLE layer and one MTP layer (code:
`config.rs`, `Hybrid`, `hc_mixers`; `sparkforge plan configs/qwen3.8-flash-next-nvfp4.json` at `bcc88bb` gives 24 op
classes, 7.338 GB context-free per token, and a planner ceiling of 31.8 tok/s at 235 GB/s and 32K). Code generation for a
hybrid emits source only for op classes whose kernels exist and leaves the rest `planned` (spec `kernel-codegen`,
"Hybrid plans generate no kernels until their op classes exist"). That spec's Flash Next scenario still lists the
seventeen kernels from before the step runtime; `sparkforge emit configs/qwen3.8-flash-next-nvfp4.json` at `bcc88bb`
generates 28 and leaves one (`shared_expert_gate`) planned.

**HyperConnection mixer.** `gemv_hc_down_inject`, `gemv_hc_down_final`, `gemv_hc_up`: the 4-stream residual's mixer as
two kernels. Down: the pending combine `state + 2 sigmoid(inj / 4) block`, the grouped Gemma RMSNorm of each stream,
and the merged down GEMV (low-rank rows plus the next mixer's injection rows; none for the final mixer), split by
stream with a deterministic last-CTA merge and self-resetting counters. Up: scaled SiLU, the up GEMV, sigmoid, and the
gated mean over the streams (code: `plan.rs`, `plan_gemv_hc`, `HcGemv`; `codegen.rs`, `HC_DOWN`, `HC_UP`; CPU
reference `src/hc.rs`). The planner folds the combine and norm op classes into the down classes with the same bytes.
- Keys: `hc_count` (streams), `hc_lowrank`, `hidden_size`, `rms_norm_eps`. Format: BF16 only (quantized HC weights are
  rejected at parse time).
- Verify rows: one per kernel, with and without a combine and a bitwise replay over a NaN sentinel; `--bench` adds an
  `hc_mixer` row (down then up) against 1.15 × weight bytes / 245 GB/s.
- Preconditions: down needs hidden a multiple of 256, at most `hc_count` injection rows, and one stream (2 × hidden
  bytes plus scratch) within 48 KiB of static shared memory; up needs `hc_lowrank` a multiple of 8 and at most 512, and
  hidden a multiple of 8. A shape that fails falls back to the plain BF16 GEMV plan, whose entry stays `planned` on the
  hybrid path.

**Gated DeltaNet (linear attention).** `gemv_gdn_in_proj` with a conv1d epilogue, and `gdn_recurrence`. The fused
MXFP8 input projection runs its q, k, v rows through the depthwise causal conv1d and SiLU and shifts the BF16 conv
state. The recurrence runs one CTA of 16 warps per value head: q and k L2 norms, the gates
`g = -exp(A_log) softplus(a + dt_bias)` and `beta = sigmoid(b)`, the gated delta rule on the FP32 state, and the gated
RMSNorm with `sigmoid(z)`. Both take separate input and output state pointers, so a step can write a second slot
(code: `plan.rs`, `plan_gdn`, `GdnPlan`; `codegen.rs`, `GDN_CONV_*`, `GDN_REC`; CPU reference `src/gdn.rs`). The
planner folds `gdn_conv1d` into `gdn_in_proj` and `gdn_gated_norm` into `gdn_recurrence`. Over a prompt chunk, one kernel,
`gdn_prefill`, does all of it from the projection's raw rows, 16 tokens at a time in block form (code: `plan_gdn_prefill`,
`GDN_PREFILL`, `src/gdn_prefill.rs`; reference `gdn::Chunk`).
- Keys: `linear_num_key_heads`, `linear_num_value_heads`, `linear_key_head_dim`, `linear_value_head_dim`,
  `linear_conv_kernel_dim`, `output_gate_type` (`sigmoid` only), `rms_norm_eps`.
- Verify rows: `gemv_gdn_in_proj` (the MXFP8 checks plus a three-step conv check) and `gdn_recurrence` (1,000
  recurrent steps against f64 with drift checked at 1, 10, 100 and 1,000, crafted extreme states and gates, a
  second-slot step; `--bench` against 35 µs) (code: `verify.rs`, `gdn_conv`, `gdn_recurrence`, `GDN_STEPS`). `gdn_prefill`:
  chunks of 1 to `--prefill-tokens` tokens against f64, split against whole, crafted tokens, and against decode's kernels
  (code: `src/verify/gdn_prefill.rs`).
- Preconditions: key head dim 128, value head dim a multiple of 16 up to 256, conv kernel 4, value heads a multiple of
  key heads, and the four input projections fused into one generated MXFP8 `gdn_in_proj`. If any fails, both GDN
  kernels stay `planned`. `gdn_prefill` also needs value heads of exactly 128; without a plan, a note gives the reason.

**QSA indexer.** `qsa_index_prep` (one block: index-query Gemma RMSNorm and partial NeoX RoPE, the raw key ring, and
each completed group's compressed bf16 key) and `qsa_index_select` (2 CTAs per SM score every completed group as
`Σ_h relu(q_h · k_g) / √d`; the last CTA selects the best groups exactly, an exact tie going to the lower group id,
and writes the selected positions padded with −1) (code: `plan.rs`, `plan_qsa_indexer`; `codegen.rs`, `QSA_INDEXER`;
CPU reference `src/qsa.rs`, after b12x 1.5.0's Apache-2.0 oracles).
- Keys: `indexer_n_heads`, `indexer_head_dim`, `indexer_kv_heads`, `indexer_compress_ratio`, `indexer_budget`,
  `partial_rotary_factor`, `max_position_embeddings`.
- Verify rows: `qsa_index_prep`, and `qsa_index_select` at contexts 1, 5, 2,051, 32,768 and the model's `max_position_embeddings` (262,144 for Flash Next) with planted
  ties, selection exactly equal to the reference's selection of the GPU's scores, and a repeat launch; `--bench` reads
  keys from DRAM with L2 evicted.
- Preconditions: one indexer key head of dim 128, a budget that divides by the compress ratio into 1–1,024 groups, an
  even rotary dim within the head, and the select kernel's static shared memory within 48 KiB (computed in u128 so no
  config can wrap it; `qsa_select_smem_bytes`). Otherwise both stay `planned` with a note.

**QSA attention.** `qsa_qk_norm_rope_kv_append` (q and k per-head norm, partial RoPE, FP8 K/V append) and
`qsa_sparse_attention` (each query head over at most budget + compress ratio − 1 selected positions, with the
sigmoid output gate from `q_proj`'s extra rows) (code: `codegen.rs`, `HYBRID_ATTENTION`; CPU reference
`qsa::sparse_attention`). Both landed with the step runtime (SHA-774, PR #68).
- Keys: heads, KV heads, `head_dim`, `partial_rotary_factor`, the indexer keys above. KV cache: FP8, because the
  checkpoint sets no `kv_cache_quant_algo` (plan note).
- Verify rows: `qsa_sparse_attention` against f64; `qsa_qk_norm_rope_kv_append` with value bytes equal to the E4M3
  encoding of the reference and key bytes within one code (code: `verify.rs`, `qsa_attention`, `qsa_append`).
- Preconditions: a QSA indexer plan, the output gate, `head_dim` a multiple of 32 and at most 1,024 (one thread per
  dimension), heads a multiple of KV heads, an even rotary dim of at least 2 (code: `codegen.rs`, `generate`).
- Status: main runs the rewrite that took Flash Next from 17.4 to 28.8 tok/s at 4K, PR #82, merged on 2026-12-02 as
  `71ae378`; it replaced the original kernel (`docs/kernels.md` Part 1 and Part 2, SHA-915; its decode-step table
  says 17.4 and its QSA table 17.5 tok/s for the same starting point).

**PLE (per-layer n-gram embeddings).** `ple_ngram_gather` (the token's n-gram rows from the NVFP4 table, dequantized),
`gemv_ple_key_proj` and `gemv_ple_value_proj` (BF16 GEMVs, key widened to the residual width), and
`ple_conv_norm_apply`: per stream, the pending combine, Gemma-RMSNormed query and key giving a sigmoid gate on the
shared value, a second norm, a `K`-tap conv with dilation `ngram_size` over a history ring, and
`out = residual + gated + silu(conv)` (code:
`codegen.rs`, `HYBRID_PLE`; CPU reference `src/ple.rs`; row hashing in `src/engine/ple.rs`).
- Keys: `ple_layer_ids` (exactly one), `ple_embed_dim`, `ple_conv_kernel_size`, `ngram_size`, `heads_per_ngram`,
  `ngram_vocab_size_base`, `split_ngram_parts`, `make_ngram_vocab_size_divisible_by`, `eos_token_id` (history pad).
- Verify rows: `ple_ngram_gather`, `ple_conv_norm_apply`, and `gemv_ple_*` as BF16 GEMVs.
- Preconditions: the table NVFP4 (either scheme), the PLE head dim a multiple of 16, conv kernel above 1. The table
  (28.8 GB for Flash Next) is resident in GPU memory or read from disk per token (code: `src/load_plan.rs`, `PleMode`).

**Hybrid embedding and sampling.** `embed_gather` writes the token's BF16 row into every stream and records the token
history; `argmax_advance` is greedy; `sample_temperature_partials` and `sample_temperature_advance` sample at a
temperature with Philox random numbers (code: `codegen.rs`, `HYBRID_EMBED`, `TEMPERATURE_SAMPLER`). Verify rows:
`embed_gather`, `argmax_advance`, `sample_temperature` (one row for the pair). The embedding kernel needs a BF16 table.
A BF16 `lm_head` uses the BF16 GEMV; an NVFP4 or MXFP8 head uses those GEMVs.

### Planned only, or missing

- **MTP draft layers** are priced as resident bytes and excluded from the decode budget; no draft step exists yet
  (code: `plan.rs`, `mtp_weight_bytes` and the plan note; `openspec/changes/add-inference-engine`, task group 4).
- **Hybrid prefill**: no GEMM tiles are planned ("MXFP8 and NVFP4 prefill arrive with milestone M7", plan note).
- **W4A16 (GPTQ, AWQ) GEMVs**: parsed and budgeted, never generated (SHA-748).
- **q/k norm and q/k/v bias on the dense path**: flagged, not generated.
- **Dense MoE and quantized dense checkpoints do not load**: the dense binding refuses MoE ("MoE weight loading is not
  supported yet") and non-BF16 formats, and sends hybrid checkpoints to `sparkforge load-weights` (code:
  `src/weights.rs`). So Qwen3-30B-A3B's kernels are checked on random inputs only.

## The `verify` coverage rule

After every check runs, `verify` adds a failing row, with infinite error, for each `generated` kernel no check covered,
saying "generated, but not loaded" or "generated, but no check ran" (code: `codegen.rs`, `unchecked_kernels`,
`unchecked_rows`; `src/estimate.rs`, `Rows::finish`; spec `gpu-verification`, "Every generated kernel is checked or
fails verification").

- **A one-kernel row covers the kernel it is named for**: `self.push("<entry>", ...)` in `verify.rs`.
- **A row for several kernels** (`attn_decode (split+combine)`, `moe layer`, `sample_temperature`) is opened with
  `log.case(&[names], row, case)`. It is pushed only after the case recorded a launch of each named kernel's own
  function, and covers only those. A case that ends without its row fails every kernel it names; cases do not nest
  (code: `src/estimate.rs`, `Case`).
- **A prefill kernel the plan schedules but the manifest lacks** fails as "planned, but missing from the manifest"
  (code: `codegen.rs`, `missing_prefill_kernels`).
- **A model with no generated kernel is refused** before a CUDA context is created (code: `codegen.rs`,
  `require_generated`).

Why the rule exists: a per-kernel check returns without a row when its kernel lookup fails, so before PR #62 a
generated kernel could drop out of the table while the run reported no failures (code comment in `codegen.rs`,
`unchecked_kernels`; SHA-857). The follow-ups (PR #67, #71, #77, #79) closed the ways a shared row could still cover a
kernel it never launched (archived changes `2026-12-01-*` under `openspec/changes/archive/`).

## How an op class is added

The checklist below is what six recent op classes did (QSA attention, PLE and the sampler came without an archived
change and are not covered), in the order they did it: HyperConnection
(`openspec/changes/archive/2026-11-28-add-hyperconnection`, PR #33), F9 MoE fusion (`2026-11-28-add-moe-f9-fusion`,
PR #39), Gated DeltaNet (`2026-11-29-add-gdn-decode`, PR #38), the QSA indexer (`2026-11-28-add-qsa-indexer`, PR #32),
NVFP4 GEMV (`2026-11-25-add-nvfp4-gemv`, PR #20) and MXFP8 GEMV (`2026-11-28-add-mxfp8-gemv`, PR #31). Each went
through an OpenSpec change first (`/openspec-propose`, then `openspec archive <change>`), with deltas to
`kernel-planning`, `kernel-codegen` and `gpu-verification`.

1. **Settle the math from a source you can cite, and write down the unknowns it answers.** The QSA indexer's proposal
   names four unknowns (compression operator, score, cache dtype, RoPE on keys) and answers each from b12x 1.5.0's
   Apache-2.0 reference oracles; the planner had assumed an FP8 cache and was wrong. HyperConnection followed the
   serving fork's `GatedResidual` and its BF16 rounding points, and settled the ticket's unknown scaled-SiLU divisor
   (`hc_count`). Never copy unlicensed code; the NVFP4 repack was re-derived from FlashInfer's Apache-2.0 source and
   checked against bytes its own functions produced (code: `src/repack.rs`).
2. **Config parsing and gap records.** If the model needs a key the parser doesn't read, add it to `RawConfig` or
   `RawHybrid` (which also removes its `unread` record), validate it in `hybrid_errors` or `from_json` with a message
   shared by parsing and `gaps`, and reject what the planner doesn't model rather than mis-budgeting it (the one-PLE
   and one-MTP rules are the precedent; code: `config.rs`). A feature that parses but isn't generated becomes a plan
   note and a `flagged` record (`QK_NORM_NOTE`). Test: `tests/gaps.rs`, `tests/plan.rs`.
3. **CPU reference first, host-only.** Each class got a new module with random operands in checkpoint format and an
   f64 reference that rounds to BF16 exactly where the source model materializes a BF16 tensor: `src/hc.rs`,
   `src/gdn.rs`, `src/qsa.rs`, `src/fp4.rs`, `src/mx8.rs`, `src/moe.rs`, `src/ple.rs`. The quantized references decode
   E2M1, E4M3 and UE8M0 with decoders of their own and never read the GPU's repacked bytes. A host test
   (`tests/<op>.rs`) recomputes the reference stage by stage on a small case.
4. **Plan.** Add a plan struct and a `plan_<op>` function that returns `None` (or leaves the GEMV `planned`) for every
   shape the kernel does not cover, derived from the target, never a hand-tuned constant per model (code: `plan.rs`
   module doc). Fold op classes the kernel absorbs into its class with the same bytes, so the decode budget does not
   move (HC: 28 → 26 classes; GDN: → 24; same 7.338 GB). Name the new kernels in the hybrid plan note. Tests: the
   Flash Next plan in `tests/flash_next.rs`, and the golden dense plans in `tests/golden/*.plan.json` unchanged.
5. **Codegen template.** Add a `const` template with `@NAME@` placeholders, `static_assert`s that restate the
   planner's preconditions, and an entry in `generate` that emits it only when its plan exists, with its argument
   names as a `pub const [&str; n]` (`HC_DOWN_ARGS`, `GDN_REC_ARGS`). Block sizes are multiples of 32 and at most
   1,024, and dynamic shared memory stays within 101,376 B (spec `kernel-codegen`, "Generated launches stay within GB10
   limits"). Shared numerics belong in helpers used by every kernel (F9 moved the per-tile NVFP4 math and the MXFP8 row
   dot into `fp4_tile_fma` and `mx8_dot`). Check on spark-5 that NVRTC compiles it for `sm_121a` and record the
   register count and absence of local-memory spills in the PR (NVFP4 and MXFP8 tasks 3.3).
6. **Verify row and its coverage guard.** Add a check to `verify.rs` that looks the kernel up, builds inputs where it
   is most likely to break (edge scales, NaN sentinels, crafted overflow and subnormal values, ties at a selection
   cutoff, long recurrences), compares against the f64 reference with the 1/64 tolerance, and pushes a row named for
   the kernel, or opens a `log.case` for a multi-kernel row. Deterministic kernels also get a bitwise replay. The
   coverage rule then fails `verify` if the row is ever lost. Two archived changes also list mutations: changes to the
   kernel (ties to the higher id, a counter not reset) that `verify` must catch (QSA indexer task 1.6, F9 MoE task 3.2).
7. **Bench.** With `--bench`, time the kernel from DRAM: rotate at least 3 × L2 (24 MiB) of weight, key or state copies
   (at least 16 expert sets for a MoE layer: 3 sets making 3 × L2 read 12–15% too fast, SHA-804),
   use realistic data, and give the row a bar from the ticket. Time a row that rotates copies with `time_us_rotated`,
   which evicts L2 first and counts the warm-ups in the numbering, and any other row with `time_us`
   ([bench-timing.md](bench-timing.md)). Several benches gave wrong numbers until they changed: rotated rows read up to
   about 13% too fast while setup's copies were still in L2 (SHA-1341),
   MXFP8 timed with all-zero scale bytes read 262–263 GB/s against 246–248 with real scales (PR #31), and the MoE layer
   and QSA select benches read from L2 until they rotated or evicted (PR #45, #53) (`docs/kernels.md` Part 2, quoting
   those PRs). The per-token estimate in `src/estimate.rs` must count the new kernel's launches per token correctly.
8. **Weight loading.** A dense BF16 tensor is copied as stored, with fused linears packed in kernel row order (code:
   `src/device_weights.rs`). A hybrid tensor is copied as stored unless the kernel needs a layout of its own: NVFP4
   routed experts are repacked into grouped buffers with an `[E, 3]` scale table, and the step runtime stacks the
   MXFP8 rows of fused projections (code: `src/load_plan.rs`, `src/engine/weights.rs`). The tensor list comes from one
   place, `src/inventory.rs`, so the plan and the loader can't disagree.
9. **Engine graph wiring.** For Flash Next, map the op class to a stage in `src/engine/program.rs` (`work`; an op it
   can't place is an error, and so is a stage with no ops), then add its launch template with buffer identities to
   `src/engine/binding.rs`, and any scratch or state to the arena (`src/engine/arena.rs`). For a dense model, add the
   launch to `src/forward.rs` (`KERNELS` and the step order) and the op to `reference::decode_step`, so the
   layer-boundary diff covers it.
10. **Docs.** Add the kernel to `docs/kernels.md`: a Part 1 scoreboard row, a Part 2 progression entry per PR with its
    numbers, and a Part 3 catalog line (the catalog moved there from the README in SHA-970, PR #83). Update the
    playbook for the kernel class in this pack.
11. **The GB10 "done" rule.** A kernel is done when `cargo run --release --features cuda -- verify <config> --bench`
    passes on a GB10, with the host, the CUDA version and the numbers in the PR (repo `CLAUDE.md`). Re-run
    `verify` on the configs already supported as a regression check, with `cargo test --release` and `cargo check
    --features cuda` on spark-5, since CI has no GPU. Only `add-hyperconnection` (task 5.2) records all of these; the
    NVFP4 and MXFP8 changes recorded a Llama BF16 regression only, and the F9 and QSA indexer changes recorded none. Save the run with
    sparkforge-probes `tools/save-run.sh` and cite its directory.

What the record suggests (unverified, inferred from the archived changes' codex-review sections): most review cycles
on these changes found precision or bookkeeping holes, not speed problems. The MXFP8 change took seven cycles of
fast-math overflow, cancellation and subnormal probes (tasks 6–12), and HyperConnection's first cycle found a shape
the planner promised but the kernel couldn't compile (`hidden_size` 2,688; task 6.1). Writing the extreme-input probes
and the shape-precondition tests before the first review would likely save cycles. Decision experiment: for the next
op class, count review findings by kind with and without probes written up front.
