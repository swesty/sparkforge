<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# Architecture patterns in current checkpoints

Last checked: 2026-12-02 (sparkforge `8cde130`; configs, modelling code and papers looked up the same day). Labels and
source names are defined in [README.md](README.md); hardware numbers are in [gb10.md](gb10.md).

What an onboarding agent meets when it opens a new `config.json`: the architecture patterns of 2024–2026 checkpoints,
the keys that signal each one, what each costs at batch-1 decode on GB10, and what sparkforge does with it today.
Costs are bytes per decode token and kernel launches; a time divides bytes by the measured 262.6 GB/s peak. Byte counts
derived from config dimensions are arithmetic, labelled unverified until a GB10 run measures them.

## How to read the status column

Status comes from `src/config.rs` and `src/gaps.rs`, and from `sparkforge gaps <config>` run on the host (code):

- **supported**: parsed, planned, and generated, but only for the family named (for most patterns here that is
  `qwen4_exp`, Qwen3.8 Flash Next).
- **rejected**: ordinary parsing refuses it; `gaps` lists a blocking `rejected` record.
- **flagged**: parsing accepts it but no kernel implements it; `gaps` lists an informational `flagged` record and the
  plan prints a note.
- **unread**: no reader takes the key; `gaps` lists a blocking `unread` record and `plan` ignores the key.
- **invisible**: the pattern has no config key at all (a default in the modelling code, or a fact of the weights), so
  `gaps` cannot list it. These are the ones that make a plan silently wrong; each is called out below.

A config that parses still gets a plan from `sparkforge plan`, gaps or not: `plan configs/inkling-2-mini.json` prints a
24-layer, all-NVFP4 plan at 5.276 GB per token (code: run on `8cde130`). That plan is wrong in the ways listed under
"Inkling 2 Mini" below. Only the gap report says so.

## Configs opened for this page

Every `gaps` result below was produced by `target/release/sparkforge gaps <file>` at `8cde130` on m5 (host only).
Hugging Face configs were fetched to the session scratchpad, not into the repository. Gated Google and Meta repositories
were read through public mirrors, named in the table.

| model | config opened | date | `gaps` verdict |
|---|---|---|---|
| Inkling 2 Mini | `configs/inkling-2-mini.json`; `thinkingmachines/Inkling-2-Mini` (byte-identical, SHA-256 `a7a34960…`), plus its `hf_quant_config.json` and safetensors header | released 2026-11-20 (model card) | parses; 28 records, 27 blocking (listed below) |
| Qwen3.8 Flash Next NVFP4 | `configs/qwen3.8-flash-next-nvfp4.json` | in repo | supported family; `vision_config` out of scope. The 7 unread keys of 2026-12-02 (`hidden_act`, `mamba_ssm_dtype`, `mtp.*`, `mtp_use_dedicated_embeddings`) are read and checked since SHA-946 |
| Qwen3-30B-A3B | `configs/qwen3-30b-a3b.json` | in repo | supported; one flagged record (`qk_norm`) |
| Llama 3.1 8B | `configs/llama-3.1-8b.json` | in repo | no gaps |
| Gemma 2 9B | `unsloth/gemma-2-9b-it` (mirror of gated `google/gemma-2-9b-it`) | paper 2024-07-31 (arXiv 2408.00118) | parses; unknown family, 10 unread (two are mirror metadata) incl. both softcaps and `sliding_window` |
| Gemma 3 27B | `unsloth/gemma-3-27b-it` (mirror) | paper 2025-03-25 (arXiv 2503.19786) | does not parse: `rope_scaling` `linear` rejected; `sliding_window`, `sliding_window_pattern` unread |
| Gemma 3n E4B | `unsloth/gemma-3n-E4B-it` (mirror) | Hub 2025-07-11 | does not parse: a list where the parser expects a number (`intermediate_size` is per layer); `altup_*`, `hidden_size_per_layer_input`, softcap unread |
| Gemma 4 26B-A4B, Gemma 4 12B | `google/gemma-4-26B-A4B-it`, `google/gemma-4-12B-it` | released 2026-04-02 (Google blog) | do not parse: every `sliding_attention` layer type rejected; 15 unread keys under `text_config` each, plus top-level ones |
| gpt-oss-20b | `openai/gpt-oss-20b` | model card 2025-08-08 (arXiv 2508.10925) | does not parse: yarn RoPE and `mxfp4` rejected, `sliding_attention` rejected, `attention_bias` flagged, `sliding_window`, `swiglu_limit` unread |
| Qwen3-Next-80B-A3B | `Qwen/Qwen3-Next-80B-A3B-Instruct` | Hub 2025-09-17 | does not parse: `partial_rotary_factor` 0.25 rejected; `linear_*`, `full_attention_interval` unread; `qk_norm` flagged |
| DeepSeek-V3.2 | `deepseek-ai/DeepSeek-V3.2` | Hub 2025-12-01 | does not parse: `kv_lora_rank`, yarn, `fp8` rejected; `index_*`, `scoring_func`, `n_group`, `topk_group`, `routed_scaling_factor` unread |
| DeepSeek-V4-Flash | `deepseek-ai/DeepSeek-V4-Flash` | released 2026-04-24 (HF blog), paper 2026-04-26 (arXiv 2606.19348) | does not parse: yarn, `fp8` rejected; `hc_*`, `compress_ratios`, `index_*`, `scoring_func` `sqrtsoftplus`, `sliding_window` unread |
| Kimi Linear 48B-A3B | `moonshotai/Kimi-Linear-48B-A3B-Instruct` | paper 2025-10-30 (arXiv 2510.26692) | does not parse: `kv_lora_rank` rejected; `linear_attn_config`, `moe_router_activation_func`, `num_shared_experts` unread |
| Llama 4 Scout | `unsloth/Llama-4-Scout-17B-16E-Instruct` (mirror) | Hub 2025-06-17 | parses; `no_rope_layers`, `attention_chunk_size`, `attn_temperature_tuning`, `floor_scale`, `use_qk_norm` unread |
| Nemotron Nano 9B v2 | `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | Hub 2026-03-05 | parses; `mamba_*`, `hybrid_override_pattern`, `ssm_state_size` unread |

Modelling code read for the mechanisms (published, `huggingface/transformers` main as of 2026-12-02, last commit to
`inkling2_loop` 2026-12-01): `models/inkling2_loop/modeling_inkling2_loop.py` and its configuration, and the modelling
files of `gemma2`, `gemma4`, `gpt_oss`, `llama4`, `deepseek_v32`, `qwen3_next` and `kimi_linear`.

## Summary

Bytes are per decode token. "How known" covers the status column; costs carry their own label in the sections below.

| pattern | config keys that signal it | seen in | GB10 decode cost | sparkforge status | How known |
|---|---|---|---|---|---|
| Sliding-window beside global attention | `sliding_window`, `sliding_window_size`, `layer_types` `sliding_attention`, `local_layer_ids`, `sliding_window_pattern`, `swa_*` | Gemma 2/3/3n/4, gpt-oss, Inkling | local layers read at most W positions of KV; Inkling at 32K reads 1.24 GB of KV instead of 6.44 GB | rejected (`sliding_attention`) or unread | code + `gaps` |
| Looped (recurrent-depth) layers | `loop_config` (`core_start`, `core_end`, `num_passes`, `gate_rank`) | Inkling | bytes per visit, not per weight: Inkling's 24 layers cost 48 visits | unread | code + `gaps` |
| Logit and MLP softcaps | `final_logit_softcapping`, `attn_logit_softcapping`, `mlp_gate_softcap`, `mlp_up_softcap`; clamp: `swiglu_limit` | Gemma 2/3n/4, Inkling; clamp in gpt-oss, DeepSeek-V4 | no bytes when fused into an epilogue | unread | code + `gaps` |
| Hybrid linear attention | `layer_types` `linear_attention` + `linear_*`; `linear_attn_config`; `mamba_*`, `hybrid_override_pattern` | Flash Next, Qwen3-Next, Kimi Linear, Nemotron-H | fixed state per layer, 2–5 MB FP32, read and written each token | supported for `qwen4_exp` only; rejected or unread elsewhere | code + `gaps` |
| Sparse attention (indexer selects positions) | `indexer_*` (QSA); `index_n_heads`, `index_head_dim`, `index_topk` (DSA); `compress_ratios` | Flash Next, DeepSeek-V3.2, DeepSeek-V4 | main attention capped at the selected positions; the indexer still scans all compressed keys | supported for `qwen4_exp` (QSA); unread elsewhere | code + `gaps` |
| MoE routing variants | `norm_topk_prob`; `scoring_func`, `routed_scaling_factor`, `route_scale`, `use_gate_bias`, `topk_method`, `n_group`, `topk_group`; shared experts | everywhere | router bytes E × H × dtype; the variants change which experts are read, not how many | softmax top-k with or without renormalization and shared experts supported; sigmoid, bias, scale, groups unread; Inkling's sigmoid is invisible | code + `gaps` |
| Attention residuals over depth | `n_layers_per_attn_res_block`, `attn_res_normalize_values` | Inkling (Kimi's AttnRes) | a few KB per call; launches, not bytes | unread | code + `gaps` |
| Relative-position terms, no-RoPE layers | `d_rel`, `rel_extent`, no `rope_theta`; `no_rope_layers` | Inkling, Llama 4 | small per-step compute; the danger is a silent RoPE | unread, and a missing `rope_theta` becomes RoPE at 10,000 (invisible) | code |
| Q/K norm, clipping, value norm | `qk_norm` family default, `use_qk_norm`, `qk_l2_clip_threshold`, `rel_l2_clip_threshold`, `use_value_norm_no_gamma` | Qwen3, Llama 4, Gemma 4, Inkling | none if fused | Qwen3 `qk_norm` flagged; the rest unread; Gemma 4's value norm is invisible | code + `gaps` |
| Log-scaled attention | `log_scaling_alpha`, `log_scaling_n_floor`; `attn_temperature_tuning`, `floor_scale`, `attn_scale` | Inkling (global layers), Llama 4 (NoPE layers) | none; it changes nothing below 8,192 positions | unread | code + `gaps` |
| MTP heads | `mtp_num_hidden_layers`, `mtp`, `num_nextn_predict_layers`, `mtp_config` | Flash Next, DeepSeek-V3.2/V4, Inkling | a draft layer per drafted token; optional for correctness | one MTP layer planned for `qwen4_exp`; unread elsewhere | code + `gaps` |
| Per-layer embeddings | `ple_*`, `ngram_*` (Flash Next); `hidden_size_per_layer_input`, `vocab_size_per_layer_input` (Gemma 3n/4) | Flash Next, Gemma 3n | KB per token, GB of table to store | supported for `qwen4_exp` (one PLE layer); unread elsewhere | code + `gaps` |
| HyperConnection / multi-stream residuals | `hc_count`, `hc_lowrank`; `hc_mult`, `hc_sinkhorn_iters`; `altup_num_inputs` | Flash Next, DeepSeek-V4, Gemma 3n | Flash Next: 1,283 MB per token of HC weights (planner), 6.1 ms per step (measured) | supported for `qwen4_exp`; unread elsewhere | code + `gaps` |
| MLA (latent KV) | `kv_lora_rank`, `q_lora_rank`, `qk_rope_head_dim`, `qk_nope_head_dim`, `v_head_dim` | DeepSeek-V2/V3/V3.2, Kimi Linear | 1,152 B of cache per position per layer against 64 KB for the same heads uncompressed | rejected (`kv_lora_rank`) | code + `gaps` |
| Large vocabularies | `vocab_size`, `unpadded_vocab_size`, `tie_word_embeddings` | Inkling 200K, gpt-oss 201K, Gemma 262K, Flash Next 248K | lm_head 0.75–1.48 GB in BF16, 2.9–5.6 ms | supported (`gemv_lm_head`); `unpadded_vocab_size` unread | code + `gaps` |

## Inkling 2 Mini, the held-out model

Design decision 2 (`openspec/changes/explore-model-onboarding-harness/design.md`, "Settled decisions") makes
`thinkingmachines/Inkling-2-Mini` the held-out model, text-only. Its config names most of the patterns on this page at
once, so it is described first; the pattern sections below refer back to it.

### What it is

24 decoder layers, hidden 2,304, 24 query heads and 8 KV heads of 128, 128 routed experts with top 8 and no shared
expert, expert width 1,152, vocabulary 201,024 (200,058 unpadded) (code: `configs/inkling-2-mini.json`). The model card
(2026-11-20) calls it a looped transformer: the middle 12 layers run three times with shared weights, so a token makes 48
layer visits, and attention mixes local and global layers. From the transformers modelling code (published,
`inkling2_loop`, 2026-12-01), not yet tried on GB10:

- **Layer types.** `layer_types` defaults to global at every sixth layer (5, 11, 17, 23) and sliding elsewhere, which
  matches `local_layer_ids`. Loop core is layers 6–17, so a token visits 8 global and 40 local layers.
- **Attention.** Queries get a learned per-head scale, then an L2 clip at 22.63; keys go through a 4-tap causal short
  convolution (static per channel on local layers, static plus per-token taps on global layers), then an L2 clip; values
  go through the same convolution, then an RMSNorm with no weight. There is no RoPE. A per-token, per-head relative
  bias over the last `rel_extent` positions (1,024) is added to the scores; a per-token sink logit absorbs probability
  mass; the output is gated by a sigmoid of the layer input before `o_proj`. Global layers also log-scale queries and
  the relative states past 8,192 positions.
- **Residual path.** Each layer's attention input and MLP input are built by attending, with a learned query, over the
  RMS-normed block summaries so far plus the running partial block; a new block summary is pushed every 6 layers. Short
  convolutions also run on the attention output and the MLP output before the residual add.
- **Loop.** Passes 2 and 3 through layers 6–17 mix a message from the previous pass into the query, key, value and MLP
  inputs through four gates per layer (a rank-64 down projection of both normed inputs, then tanh forget and message
  gates). Each visit keeps its own KV cache and convolution state (HF blog, 2026-11-20; `cache_offset` in the code).
- **MoE.** Sigmoid scores (the config class default `scoring_func = "sigmoid"`; the checkpoint's config has no such
  key), top 8 chosen on scores plus a per-expert bias, weights renormalized over the 8 and multiplied by `route_scale`
  8. Expert SwiGLU with tanh softcaps: the gate's linear factor at 4 and `up` at 25, the sigmoid seeing the raw gate.
- **Head.** `lm_head` has 200,058 rows and its logits go through a tanh softcap at 30.
- **MTP.** A separate three-layer drafter in `mtp.safetensors` (636 MB), with its own `mtp_config` (RoPE at 10^6 and
  sliding layers), reading the inputs of visits 5, 23 and 41 and the final state (HF blog).

### Weight formats: what config.json does not say

`config.json` declares uniform ModelOpt NVFP4. The real layout is in `hf_quant_config.json` and the safetensors header
(published: both fetched from the Hub 2026-12-02; not yet tried on GB10):

- Routed experts in layers 0–19 are NVFP4: U8 packed weights, E4M3 scales per 16 elements, plus a per-expert F32 `amax`
  and one `outer_scale_denominator`. That is not ModelOpt's `weight_scale_2` naming, and the declared activation rule is
  per-token NVFP4 with a `fouroversix_mae` scale choice.
- Routed experts in layers 20–23 are MXFP8: E4M3 weights and one U8 (UE8M0) scale per 32 elements along K
  (`w13_weight_scale` is `[128, 2304, 72]`). `hf_quant_config.json` says `weight_block_shape [32, 32]`, but the scale
  tensor's shape is per row.
- Everything else is BF16: attention projections (`wq_du` `[3072, 2304]`, `wk_dv` `[1024, 2304]` and so on), the
  router, the embedding and `unembed` (`[201024, 2304]`, padded). Attention-residual queries and router biases are F32.
- Tensor names sit under `model.llm.`, which is not one of `config.rs`'s `TEXT_PREFIXES` (code).

So sparkforge's plan prices attention as NVFP4 and reads the format as uniform (code: `plan` output above), when about
half of the decode bytes are BF16 attention weights (unverified: 2,582 of 5,484 MB in this page's estimate).

### The gap report

`sparkforge gaps configs/inkling-2-mini.json` at `8cde130` (code; the Hub copy gives the same 28 records). It parses,
`unread_complete` is true, and 27 of 28 records block:

| kind | path | value |
|---|---|---|
| unknown_family | `text_config.model_type` | `inkling2_loop_text` |
| unread | `text_config.attn_res_normalize_values` | true |
| unread | `text_config.d_rel` | 16 |
| unread | `text_config.final_logit_softcapping` | 30.0 |
| unread | `text_config.local_layer_ids` | 20 layer ids (all but 5, 11, 17, 23) |
| unread | `text_config.log_scaling_alpha` | 0.1 |
| unread | `text_config.log_scaling_n_floor` | 8192 |
| unread | `text_config.loop_config` | core layers 6–17 (`core_end` 18, exclusive), 3 passes, gate rank 64, `is_varloop` false |
| unread | `text_config.mlp_gate_softcap` | 4.0 |
| unread | `text_config.mlp_up_softcap` | 25.0 |
| unread | `text_config.model_max_length` | 1048576 |
| unread | `text_config.n_layers_per_attn_res_block` | 6 |
| unread | `text_config.o_bias` | false |
| unread | `text_config.q_bias` | false |
| unread | `text_config.qk_l2_clip_threshold` | 22.627… |
| unread | `text_config.rel_extent` | 1024 |
| unread | `text_config.rel_l2_clip_threshold` | 8.0 |
| unread | `text_config.route_scale` | 8.0 |
| unread | `text_config.sconv_kernel_size` | 4 |
| unread | `text_config.sliding_window_size` | 1024 |
| unread | `text_config.swa_head_dim` | 128 |
| unread | `text_config.swa_num_attention_heads` | 24 |
| unread | `text_config.swa_num_key_value_heads` | 8 |
| unread | `text_config.unpadded_vocab_size` | 200058 |
| unread | `text_config.use_gate_bias` | true |
| unread | `text_config.use_value_norm_no_gamma` | true |
| unread | `mtp_config` | top-level key beside `text_config` |
| out_of_scope (info) | `vision_config` | the vision tower |

What the report cannot list (code: read from `config.rs`, checked against the modelling code above):

- **Absent RoPE.** There is no `rope_theta`, and `ModelSpec::from_json` defaults it to 10,000, so the plan applies RoPE
  the model never uses.
- **Sigmoid routing.** The scoring function is a class default with no key, so a parser that read `route_scale` and
  `use_gate_bias` and nothing else would still route with softmax.
- **Formats.** The per-module formats are in `hf_quant_config.json`, which no reader opens; `config.json`'s uniform
  NVFP4 parses cleanly.
- **Attention extras.** The sink logit, the output gate, the relative-bias weights and the dynamic convolution taps
  exist only as tensors.

### Byte budget on GB10 (unverified arithmetic)

From the shapes above, BF16 KV cache assumed, at 262.6 GB/s. A GB10 run of an accepted engine would replace it.

| item | per visit | visits | per token |
|---|---|---|---|
| attention projections, BF16 (q, k, v, rel, output gate, o, sink: 26.9 M parameters) | 53.8 MB | 48 | 2,582 MB |
| routed experts, NVFP4, 8 of 128 | 35.8 MB | 44 | 1,577 MB |
| routed experts, MXFP8, 8 of 128 (layers 20–23) | 65.7 MB | 4 | 263 MB |
| loop message gates, BF16 (4 per layer, passes 2 and 3) | 4.7 MB | 24 | 113 MB |
| router, BF16 | 0.6 MB | 48 | 28 MB |
| `lm_head`, BF16, 200,058 × 2,304 | | 1 | 922 MB |
| **weights** | | | **5,484 MB** |
| KV at 4K: 8 global visits × 4 KB × 4,096 + 40 local × 4 KB × 1,024 | | | 302 MB |
| KV at 32K | | | 1,242 MB |
| **total at 4K / 32K** | | | **5.79 GB (22.0 ms, 45 tok/s) / 6.73 GB (25.6 ms, 39 tok/s)** |

For scale, Flash Next reads 7.34 GB per token by the planner's count (code: `sparkforge plan`) and decodes at 28.8 tok/s in a
34.2 ms step (measured: `docs/performance.md`, from probes:SHA-916-decode-byte-budget and SHA-915). Short convolutions, attention
residuals and norms add a few hundred KB, ignored here. Launches: with the fusions the existing kernels already do, a
visit needs about 10–13 launches (attention-residual input and norm, the projections (three GEMVs in passes 2 and 3,
where q, k and v take different gated inputs), conv/clip/KV append, attention, gated `o_proj`, post-attention conv and
residual, MLP residual input and norm, router, expert gate/up, expert down, post-MLP conv), so 480–620 per token
(unverified). On Flash Next, 51 latency-bound launches cost 0.87 ms per step (measured: `docs/performance.md`), so
Inkling's many small kernels matter at a 22 ms step.

## Sliding-window and global attention

**What it computes.** A local (sliding-window) layer attends only to the last W positions; a global layer attends to all
of them. Models interleave the two: Gemma 2 alternates them with W = 4,096 (config; transformers `gemma2` config
default); Gemma 3 uses five local layers per global layer at W = 1,024 (`sliding_window_pattern` 6); Gemma 4 keeps 5:1
at 1,024 with the last layer global (`layer_types`); gpt-oss alternates at W = 128; Inkling uses 5:1 at 1,024
(published: the configs and modelling code above, not yet tried on GB10).

**Keys.** `sliding_window` (Gemma, gpt-oss, DeepSeek-V4), `sliding_window_size` (Gemma 2 has both; Inkling),
`layer_types` entries `sliding_attention` (Gemma 3n/4, gpt-oss), `sliding_window_pattern` (Gemma 3), `local_layer_ids`
(Inkling), `cache_implementation: hybrid` (Gemma, Llama 4). Watch for per-type head shapes: Inkling's `swa_head_dim`,
`swa_num_attention_heads` and `swa_num_key_value_heads`; Gemma 4's `global_head_dim` 512, `num_global_key_value_heads`
and `attention_k_eq_v` (global layers reuse the key projection as the value) (published: configs opened).

**GB10 cost** (unverified arithmetic). A local layer's KV read is capped at W positions × 2 × KV heads × head_dim ×
bytes. For Inkling that is 4 MB per local visit (BF16), and the 40 local visits read 168 MB at any context past 1,024;
the 8 global visits read 1.07 GB at 32K. Were all 48 visits global, KV at 32K would be 6.44 GB, so the windows save
5.2 GB per token there, more than the model's weights. At 4K they save 0.5 GB. The local KV can also be a ring of W
entries rather than the full context, which saves capacity on a 128 GB machine shared with the weights. A small W
(gpt-oss's 128) makes the local attention latency-bound rather than bandwidth-bound: one split per KV head is enough.

**sparkforge status** (code). `layer_kind` accepts only `linear_attention` and `full_attention`, so every
`sliding_attention` entry is a blocking `rejected` record (Gemma 4: 25 of 30 layers; gpt-oss: 12 of 24). Configs
without `layer_types` parse, and the window keys are blocking `unread` records. The generated decode attention
(`attn_decode_split` and `attn_decode_combine`, GQA flash-decoding with split-K) has no window bound, no sink and no
per-type head shape.

## Looped (recurrent-depth) layers

**What it computes.** A block of layers runs several times per token with the same weights, often with a learned gate
mixing each pass with the last. Published work: recurrent depth with a fixed block run a variable number of times
(arXiv 2502.05171, 2025-02-07); looped language models (Ouro, arXiv 2510.25741, 2025-10-29); Inkling runs layers 6–17
three times with rank-64 message gates and calls itself the lab's first looped release (model card, 2026-11-20).

**Keys.** Inkling: `loop_config` with `core_start` 6, `core_end` 18 (exclusive), `num_passes` 3, `gate_rank` 64,
`is_varloop` false (code: config). The modelling code's `total_num_hidden_layers` is the visit count, 48.

**GB10 cost** (unverified). At batch 1 each visit streams its weights again: the core's NVFP4 experts alone are 12 ×
128 × 4.5 MB ≈ 6.9 GB, far beyond the 24 MiB L2, and each pass routes to its own experts, so no pass reuses another's
reads. Inkling's weights would cost 3.21 GB per token without the loop and cost 5.48 GB with it: the loop saves
memory capacity, not bandwidth. KV and convolution state also scale with visits, not layers. The gates add 113 MB per
token and about four small launches per visit. A variable loop count (`is_varloop` true) would make the step's kernel
list data-dependent, which a fixed CUDA graph per step cannot express without one graph per pass count.

**sparkforge status** (code). `loop_config` is unread. The planner, `forward.rs` and the step program index layers
0..`num_hidden_layers` once each; nothing maps a visit to a weight layer plus a cache slot.

## Logit and MLP softcaps

**What it computes.** A softcap replaces x with c · tanh(x / c), bounding values smoothly at ±c. Gemma 2 softcaps the
attention scores at 50 and the final logits at 30 (config; transformers `gemma2`); Gemma 3 dropped both
(`attn_logit_softcapping` and `final_logit_softcapping` are null) and Gemma 3n and Gemma 4 keep the final one at 30
(configs). Inkling softcaps the final logits at 30 and, inside each expert's SwiGLU, the gate's linear factor at 4 and
`up` at 25 (published: transformers `inkling2_loop`). A related hard clamp: gpt-oss limits the SwiGLU gate above and
`up` on both sides at `swiglu_limit` 7 (transformers `gpt_oss`); DeepSeek-V4-Flash has `swiglu_limit` 10 (config).

**GB10 cost** (unverified). No bytes when fused: the MLP caps belong in the expert gate/up epilogue where SiLU is
computed today, the final cap in the `lm_head` epilogue or the argmax. As a separate kernel the final cap would read
and write 0.8 MB of FP32 logits, one launch. An attention-score softcap sits inside the attention kernel's score loop,
a tanh per score; transformers turns SDPA off for Gemma 2 for this reason (`gemma2`, `_supports_sdpa`).

**A trap for the judge** (unverified, from the math). tanh is strictly increasing, so the final softcap never changes
the greedy argmax, and a missing final softcap passes any top-1 check. It does change every logprob, which the harness
gate checks (tasks.md 3.3, 3.4), and sampling at temperature above 0. The MLP softcaps change the hidden state and show
up in the per-layer diff.

**sparkforge status** (code). All four softcap keys and `swiglu_limit` are unread.

## Hybrid linear attention

**What it computes.** Most layers replace softmax attention with a recurrence over a fixed-size state, so per-token cost
does not grow with context; a few full (or sparse) attention layers remain. Gated DeltaNet updates a per-head matrix
state with a scalar decay and a delta-rule write (arXiv 2412.06464, 2024-12-09); Kimi Delta Attention makes the decay
per channel through a low-rank forget gate (arXiv 2510.26692, 2025-10-30; transformers `kimi_linear`,
`KimiLinearForgetGate`); Mamba-2 is a scalar-decay state-space recurrence (arXiv 2405.21060, 2024-05-31).
Ratios: Qwen3-Next and Flash Next put full attention at every fourth layer (`full_attention_interval` 4); Kimi Linear
has 7 MLA layers among 27 (`full_attn_layers`); Nemotron Nano 9B v2 has 27 Mamba layers, 4 attention layers and 25 MLP
layers in its `hybrid_override_pattern` (configs).

**Keys.** `layer_types` with `linear_attention`, `linear_num_key_heads`, `linear_num_value_heads`,
`linear_key_head_dim`, `linear_value_head_dim`, `linear_conv_kernel_dim` (Qwen3-Next, Flash Next);
`linear_attn_config` with `kda_layers`, `full_attn_layers`, `short_conv_kernel_size` (Kimi Linear); `mamba_num_heads`,
`mamba_head_dim`, `ssm_state_size`, `n_groups`, `conv_kernel`, `hybrid_override_pattern` (Nemotron-H).

**GB10 cost.** The state is read and written every token: Flash Next's 36 GDN layers hold 48 value heads × 128 × 128
FP32 = 3.1 MB each, 226.5 MB of state traffic per token (code: `Gdn::state_bytes`; planner row in
`docs/performance.md`). Measured on Flash Next, `gdn_recurrence` takes 0.75 ms per step for 36 launches and its
writes hit L2 (measured: `docs/performance.md`, SHA-916). Qwen3-Next and Kimi Linear hold 2.1 MB per layer and
Nemotron Nano's Mamba layers 5.2 MB per layer if kept in FP32 (unverified arithmetic). The input projections, not the
recurrence, dominate: Flash Next's `gemv_gdn_in_proj` is 6.89 ms per step (measured, same source). See
[playbooks/gdn-recurrence.md](playbooks/gdn-recurrence.md).

**sparkforge status** (code). Gated DeltaNet with its conv1d epilogue is supported for `qwen4_exp` only
(`gdn.rs`, `config.rs` `Gdn`). On any other family, `linear_attention` layers are rejected
(`linear_attention_error`); Qwen3-Next stops earlier at its partial rotary factor and reads none of its `linear_*` keys
because only the `qwen4_exp` reader takes them. KDA and Mamba keys are unread. Nemotron Nano parses, so `plan` treats
its Mamba layers as attention layers.

## Sparse attention

**What it computes.** A cheap indexer scores past positions (or compressed groups of them) for each query, and the main
attention reads only the best few. Native Sparse Attention combines compressed, selected and sliding branches (arXiv
2502.11089, 2025-02-16). DeepSeek-V3.2's indexer scores every past key with 64 small heads (ReLU of q·k, weighted per
head by a projection of the token) and keeps the top 2,048 (config; transformers `deepseek_v32`, `DeepseekV32Indexer`).
DeepSeek-V4 alternates compressed sparse attention (4× compression with an indexer) and heavily compressed attention
(128× compression, dense), each with a sliding branch (HF blog, 2026-04-24; `compress_ratios` in the config). Flash
Next's QSA compresses index keys by 4 and attends at most 2,048 selected positions plus the incomplete group (code:
`config.rs` `Qsa::selected_positions`, `qsa.rs`).

**Keys.** `indexer_n_heads`, `indexer_head_dim`, `indexer_kv_heads`, `indexer_compress_ratio`, `indexer_budget`,
`output_gate_type` (Flash Next); `index_n_heads`, `index_head_dim`, `index_topk` (DeepSeek-V3.2/V4); `compress_ratios`,
`compress_rope_theta`, `sliding_window` (DeepSeek-V4).

**GB10 cost.** The main attention's bytes stop growing at the budget: Flash Next's `qsa_sparse_attention` costs 0.50 ms
per step for 12 layers after the SHA-915 rewrite, and decode at 4K and 32K is within 3% of the 103-token rate
(measured: `docs/performance.md`, probes:runs/2026-12-01-SHA-915-nsys-node-4096, `-ctx-sweep-32768` and `-ctx-sweep-smoke`;
PR #82 open). The kernel shape matters
more than the bytes: the first version, one CTA per query head walking positions, took 23.5 ms per step at 4K
(measured, same source). The indexer's scan still grows with context: at 32K, 8,192 compressed keys per layer.
See [playbooks/qsa-attention.md](playbooks/qsa-attention.md).

**sparkforge status** (code). QSA is supported for `qwen4_exp`. DSA and V4 keys are unread; DeepSeek-V3.2 is rejected
first at `kv_lora_rank`.

## MoE routing variants

**What it computes, by variant** (published: transformers modelling files named, configs opened; not yet tried on GB10
except the first two):

| variant | what the router does | models | sparkforge |
|---|---|---|---|
| softmax over all experts, top k, renormalize (`norm_topk_prob` true) | weights sum to 1 over the k | Qwen3-Next, Flash Next (default true), Gemma 4 (plus a learned per-expert scale) | supported (`moe_router`); renormalization from the key or the family default (code: `config.rs` `Moe`) |
| softmax over all, top k, no renormalization | weights sum to less than 1 | the parser's default for a family whose config omits `norm_topk_prob` (no config opened here uses it; Qwen3-30B-A3B sets it true) | supported |
| top k on logits, softmax over the k | same as renormalized softmax | Mixtral, gpt-oss | parsed as renormalized for `mixtral` (not a supported family); gpt-oss's `experts_per_token` duplicate is unread |
| sigmoid scores, top k on score plus a bias, renormalize, multiply by a scale | the bias balances load and only affects the choice | DeepSeek-V3/V3.2 (`scoring_func`, `routed_scaling_factor` 2.5), Kimi Linear (`moe_router_activation_func`, 2.446), Inkling (`use_gate_bias`, `route_scale` 8, sigmoid by default) | unread; Inkling's sigmoid invisible |
| expert groups: top groups first, then top k inside them | `n_group` 8, `topk_group` 4 | DeepSeek-V3.2; Kimi Linear (one group) | unread |
| other scores | `sqrtsoftplus`; hash routing in the first `num_hash_layers` layers (inferred from the key name) | DeepSeek-V4 | unread |
| top 1, sigmoid of the chosen logit, plus a shared expert | the shared expert is always added | Llama 4 Scout | parses and plans "16 experts, top-1, shared 0" (code: `plan`): softmax weighting and no shared expert, both invisible; `moe_layers` and `intermediate_size_mlp` are unread |

**Shared experts.** `n_shared_experts` and `shared_expert_intermediate_size` are read (code: `RawConfig`); Flash Next's
shared expert is supported. Kimi Linear spells it `num_shared_experts`, which is unread. Gemma 4 26B-A4B has no
shared-expert key: a dense MLP of width 2,112 runs beside the MoE block and the two outputs are summed (transformers
`gemma4`), which the model card counts as one shared expert.

**GB10 cost.** The router reads E × H × dtype bytes: 0.59 MB for Inkling in BF16 (unverified arithmetic). Flash Next's
router (512 × 2,560 BF16, 2.6 MB) reaches only 59% of peak in the graph, 0.82 ms per step (measured: playbook below).
The variants change which experts are read, never how many, so a wrong scoring function costs nothing in time and
everything in correctness: wrong experts give plausible but wrong output. See
[playbooks/moe-grouped-gemv.md](playbooks/moe-grouped-gemv.md) and [moe-routing-flash-next.md](moe-routing-flash-next.md).

**Silent misreads to check** (code: `ModelSpec::from_json`). MoE is planned only when both `num_experts` (aliases
`num_local_experts`, `n_routed_experts`) and `num_experts_per_tok` are present. Gemma 4 (`top_k_experts`) and Kimi
Linear (`num_experts_per_token`) spell top k differently, so a parser that got past their other rejections would plan
them dense. The expert width falls back from `moe_intermediate_size` to `intermediate_size`, which is right for
Inkling (its config class maps one to the other) and wrong for Gemma 4, where `intermediate_size` is the dense MLP.

## Attention residuals over depth

**What it computes.** Instead of adding every layer's output to one running residual with weight 1, each layer builds
its input by softmax attention, with a learned query, over earlier outputs; the block variant attends over per-block
summaries to bound memory (Kimi team, "Attention Residuals", arXiv 2603.15031, 2026-03-16). Inkling uses the block
form with 6-layer blocks: at most 4 completed block summaries plus the partial one, for both the attention and the MLP
input (published: transformers `inkling2_loop`, `Inkling2LoopBlockAttentionResidual`).

**Keys.** `n_layers_per_attn_res_block` 6, `attn_res_normalize_values` true (Inkling).

**GB10 cost** (unverified). Up to 5 vectors of 2,304 FP32 values per call, about 46 KB, plus a learned query: bytes
are negligible, but it runs twice per visit (96 times per token) and sits on the critical path. Fused into the
following RMSNorm it adds no launch; standalone it adds two latency-bound launches per visit. The block summaries
(4 × 2,304 FP32 = 37 KB) stay resident for the whole token.

**sparkforge status** (code). Unread. sparkforge's residual is `residual_add`, plus the HyperConnection mixer for
`qwen4_exp`.

## Relative-position terms and no-RoPE layers

**What it computes.** Inkling uses no rotary embedding; position enters through a per-token, per-head bias added to
the scores for distances below `rel_extent`: a 16-dimensional relative state, scaled and L2-clipped at 8, mixes a
learned bank of 16 bias-versus-distance profiles (`proj`, 16 × 1,024); the bias is 0 beyond the extent (published:
transformers `inkling2_loop`, `Inkling2LoopRelativePositionBias`). Llama 4 Scout skips RoPE on every fourth layer
(`no_rope_layers`, where 1 means RoPE is used), and its RoPE layers attend within 8,192-token chunks
(`attention_chunk_size`) (published: transformers `llama4`; config). Gemma 4 uses separate RoPE settings per layer type,
with partial rotation on global layers (`rope_parameters.full_attention`) (config).

**GB10 cost** (unverified). Inkling: a 24 × 16 by 16 × 1,024 product (24,576 values) per attention per step, then a
gather by distance inside the score loop; no extra KV bytes. The relative projection (384 rows of the input
projection) is counted in the byte budget above.

**sparkforge status** (code). `d_rel` and `rel_extent` are unread, `no_rope_layers` and `attention_chunk_size` are
unread, and the per-type `rope_parameters` entries are unread. The absence of `rope_theta` is invisible: `from_json`
defaults it to 10,000 and `rope_kv_append` rotates every head. Gemma 4's partial rotation on global layers would be
rejected on a dense model (`partial_rotary_error`) if it were read.

## Q/K norm, clipping and value norm

**What it computes.** Per-head normalization of queries and keys before the dot product bounds the attention logits.
Qwen3 applies an RMSNorm with a weight to q and k (sparkforge's flagged `qk_norm`); Llama 4 applies a weightless one on
its RoPE layers only (`use_qk_norm`); Gemma 4 normalizes q and k with weights and the values with no weight, and sets
the score scale to 1 (transformers `gemma4`). Inkling instead clips: a query gets a learned per-head scale and is
shrunk to L2 norm 22.63 (= √512) if longer; a key is clipped the same way after its short convolution; a value gets a
weightless RMSNorm (`use_value_norm_no_gamma`) (transformers `inkling2_loop`).

**Keys.** None for Qwen3 (a family default) or for Gemma 4's value norm (always on); `use_qk_norm` (Llama 4);
`qk_l2_clip_threshold`, `rel_l2_clip_threshold`, `use_value_norm_no_gamma` (Inkling).

**GB10 cost** (unverified). A reduction over 128 values per head, in registers, fused into the projection epilogue or
the KV append; no bytes. The clipped or normed key is what goes in the cache, so the order matters.

**sparkforge status** (code). Qwen3's `qk_norm` is flagged (`plan::QK_NORM_NOTE`: decode output is wrong until it is
generated). `use_qk_norm` and the Inkling keys are unread. Gemma 4's value norm is invisible.

## Log-scaled attention

**What it computes.** Queries are multiplied by a factor that grows with the log of the position, so attention stays
sharp at long context (Scalable-Softmax, arXiv 2501.19399, 2025-01-31). Inkling's global layers use 1 + 0.1 · ln(max((p
+ 1) / 8,192, 1)) on the queries and the relative states; Llama 4's NoPE layers use 1 + 0.1 · ln(1 + floor((p + 1) /
8,192)) (published: transformers `inkling2_loop` `Inkling2LoopLogScale`, `llama4`).

**Keys.** `log_scaling_alpha`, `log_scaling_n_floor` (Inkling); `attn_temperature_tuning`, `attn_scale`, `floor_scale`
(Llama 4).

**GB10 cost.** One scalar per step, folded into the query epilogue; no bytes (unverified).

**A trap for the judge** (unverified, from the formula). Both factors are exactly 1 up to about position 8,190, so no
prompt or bench context shorter than that tests them. A bench at 4K passes with the scaling missing; the 32K context
catches it. Inkling's local layers don't log-scale at all.

**sparkforge status** (code). All five keys are unread.

## MTP heads

**What it computes.** Extra draft layers predict one or more tokens past the next, for speculative decoding; the main
model verifies the drafts. DeepSeek-V3 introduced its MTP module (arXiv 2412.19437, 2024-12-27). Flash Next has one MTP
layer (`mtp_num_hidden_layers` 1); DeepSeek-V3.2 and V4 one each (`num_nextn_predict_layers`); Inkling a three-layer
drafter with its own attention config, `block_size` 8 and a `markov_head_type` (configs).

**GB10 cost.** Each drafted token runs the draft layers at M = 1; each verify step runs the main model at M = 2..5 and
reads each distinct expert once. On Flash Next a verify step at M = 5 reads about 10.4 GB against 7.34 GB for one
token (unverified arithmetic from measured routing, [moe-routing-flash-next.md](moe-routing-flash-next.md)). vLLM's
production Flash Next recipe with MTP k = 4 decodes at 43.0 tok/s against 28.3 without (measured: README, SHA-914). See
[playbooks/gemv-m2-5.md](playbooks/gemv-m2-5.md).

**sparkforge status** (code). For `qwen4_exp` the planner budgets at most one MTP layer (`config.rs`: more is a
rejection); speculative decoding itself is not built (SHA-775). Inkling's `mtp_config` and DeepSeek's
`num_nextn_predict_layers` are unread. MTP is optional for correctness: the judge checks the main model's tokens.

## Per-layer embeddings

**What it computes.** A large lookup table gives each layer (or one layer) an extra input keyed by the token or recent
token n-grams. Flash Next hashes 2- and 3-grams into a table and feeds layer 2 (`ple_layer_ids` [2], `ngram_size` 3,
`ngram_vocab_size_base` 20,000,000) (code: config, `ple.rs`). Gemma 3n gives each of its 35 layers a 256-wide slice
keyed by the token (`hidden_size_per_layer_input` 256, `vocab_size_per_layer_input` 262,144) (config); the Gemma 4 12B
and 26B configs carry the keys with width 0, so the feature is off there.

**GB10 cost** (unverified). A few KB per token (Gemma 3n: 35 × 256 × 2 B = 18 KB) but a table of gigabytes (Gemma
3n: 262,144 × 8,960 × 2 B = 4.7 GB in BF16), which competes with weights for unified memory. sparkforge serves Flash
Next's table from disk with a gather before each graph replay (README); its PLE projections are 65.5 MB per token
(code: planner row in `docs/performance.md`).

**sparkforge status** (code). Supported for `qwen4_exp`, with exactly one PLE layer (`hybrid_errors`). Gemma 3n's keys
are unread, and its per-layer `intermediate_size` list stops parsing first.

## HyperConnection and multi-stream residuals

**What it computes.** The residual stream is widened to S parallel streams, mixed before and after each block by
small learned matrices (Hyper-Connections, arXiv 2409.19606, 2024-09-29). DeepSeek's manifold-constrained version keeps
the mixing matrix doubly stochastic with Sinkhorn iterations (mHC, arXiv 2512.24880, 2025-12-31) and is used in
DeepSeek-V4 with 4 streams (`hc_mult` 4, `hc_sinkhorn_iters` 20) (config; arXiv 2606.19348). Flash Next uses 4 streams
with a rank-320 projection (`hc_count`, `hc_lowrank`) (code: config). Gemma 3n's AltUp also carries 4 parallel inputs
(`altup_num_inputs` 4) (config).

**GB10 cost.** On Flash Next the HyperConnection weights are 1,283.2 MB per token by the planner's count (code; Nsight
Compute matched the planned bytes within 1% per GEMV), and `gemv_hc_down_inject` and `gemv_hc_up` take 3.24 and
2.84 ms per step at 72% and 82% of 273 GB/s (measured: `docs/performance.md`, SHA-916).
Sinkhorn on a 4 × 4 matrix is negligible compute but serial: fused or it costs launches (unverified). See
[playbooks/hyperconnection.md](playbooks/hyperconnection.md).

**sparkforge status** (code). Supported for `qwen4_exp` (`hc.rs`, generated mixer kernels). DeepSeek-V4's `hc_*` keys
and Gemma 3n's `altup_*` keys are unread.

## MLA (latent attention)

**What it computes.** Keys and values are projected through a shared low-rank latent (`kv_lora_rank` 512) plus a small
decoupled RoPE part (`qk_rope_head_dim` 64); at decode the latent is what the cache stores, and the up-projections can
be folded into the query and output (DeepSeek-V2, arXiv 2405.04434, 2024-05-07). Used by DeepSeek-V2, V3 and V3.2, and
by Kimi Linear's full-attention layers (configs). DeepSeek-V4-Flash has no `kv_lora_rank`: one shared KV head of 512
with low-rank query and output projections and compressed attention instead (config; arXiv 2606.19348).

**GB10 cost** (unverified arithmetic). (512 + 64) × 2 B = 1,152 B of BF16 cache per position per layer, against 64 KB
for 128 heads of uncompressed K and V of 128: MLA turns a long-context decode from KV-bound back into weight-bound. The
absorbed decode attention reads the latent once for all heads, which makes it compute-heavier per byte than GQA.

**sparkforge status** (code). Rejected: `kv_lora_rank` triggers `MLA_UNSUPPORTED` before anything else is planned.
DeepSeek-V4 passes that check and is stopped by its yarn RoPE, its `fp8` format and 21 unread keys.

## Large vocabularies

**What it computes.** The output projection has one row per token: 128K (Llama 3.1), 151–163K (Qwen3, Kimi), 200–202K
(Inkling, gpt-oss, Llama 4), 248K (Flash Next), 262K (Gemma 3/4) (configs).

**GB10 cost.** One `lm_head` GEMV per token: 0.75 GB (Kimi Linear) to 1.48 GB (Gemma 4 26B-A4B, tied to the
embedding) in BF16, 2.9 to 5.6 ms at 262.6 GB/s (unverified arithmetic). Flash Next's BF16 `gemv_lm_head` (248,320 ×
2,560, 1.27 GB) reads 238 GB/s in the graph, 5.34 ms per step, the fourth-largest kernel over its floor (measured:
`docs/performance.md`; [playbooks/gemv-m1.md](playbooks/gemv-m1.md)). For Inkling it is 922 MB, 16% of the 4K step.
Argmax over 200K logits is latency-bound; see [playbooks/sampler.md](playbooks/sampler.md).

**Padded vocabularies** (published: Inkling header and modelling code). Inkling's embedding and `unembed` tensors have
201,024 rows, but HF's `lm_head` has `unpadded_vocab_size` 200,058 rows. An engine must either project only the
200,058 real rows or keep the 966 padding logits out of the argmax and the logprob normalization, whatever the padding
rows hold. Zero rows are not safe: they give logits of exactly 0, which win a greedy argmax at any position where every
real logit is negative, and add 966 to the softmax denominator. Projecting all 201,024 rows also reads 4.5 MB more.

**sparkforge status** (code). Supported: `gemv_lm_head` sized by `vocab_size` (`inventory.rs`), BF16 or MXFP8 per the
format map. `unpadded_vocab_size` is unread, so today the head would be planned at 201,024 rows.

## Order to support them in

Unverified throughout: a plan for the rehearsal (tasks.md 10.1, by 13 December) and the Inkling run (10.2, by 20
December), grounded in design decision 2 and the gap reports above. The decision experiment for each step is the
harness's own per-layer golden diff, which names the first layer over the gate (tasks.md 3.6).

**Rehearsal model.** Decision 2 asks for a model whose new ops are a subset of Inkling's. No config opened here is a
strict subset:

- Gemma 2 9B is the nearest to the rule. It parses and is dense, and of its 8 unread model keys, `sliding_window`
  (with its duplicate `sliding_window_size`) and `final_logit_softcapping` are Inkling ops. `attn_logit_softcapping`,
  `query_pre_attn_scalar` and the GELU activation are not, and neither is Gemma math that has no key at all (a (1 + w) RMSNorm weight, post-block norms, an embedding
  scale) (published: transformers `gemma2`).
- Gemma 4 26B-A4B overlaps Inkling more: the same 1,024 window at 5:1, the same final softcap of 30, the same 128
  experts with top 8, a value norm, and a 262K vocabulary. It also brings per-type RoPE with partial rotation, a K = V
  global attention, a dense MLP beside the MoE, a per-expert scale and GELU, none of which Inkling has.

Choosing between the two is a spec decision for 10.1. The test is the one 10.1 names: diff the two gap reports. Gemma
4 exercises more of what Inkling needs, at the cost of non-Inkling work.

**Inkling, front to back.** The per-layer diff checks layers in order, and layers 0–5 involve no loop, so the order
follows the layers:

1. **Make the plan honest first.** RoPE off when `rope_theta` is absent, sigmoid routing, the real per-module formats
   from `hf_quant_config.json` (BF16 attention, NVFP4 layers 0–19 with the new scale convention, MXFP8 layers 20–23),
   the `model.llm.` prefix, the unpadded head. None of these is a gap record, and each makes every later diff wrong.
2. **Layers 0–4: the local attention block.** Sliding window 1,024 with a ring KV, short convolutions on K, V and both
   block outputs, query scale and clip, key clip, value norm, relative bias, sink, output gate, block attention
   residuals, sigmoid routing with bias and `route_scale`, and the MLP softcaps. Most of the byte budget is here.
3. **Layer 5: the global variant.** Dynamic convolution taps, log scaling (tested only past position 8,191) and the
   first block-summary push.
4. **Layers 6–17: the loop.** Visit-indexed weights and caches, the message gates and the cross-pass message
   retrieval. It adds 24 visits and 2.3 GB per token.
5. **Layers 18–23 and the head.** MXFP8 experts in layers 20–23 (a format sparkforge already generates, per row), the
   final softcap and the 200,058-row head. The softcap moves logprobs but not top-1.
6. **MTP drafter last.** Optional for correctness. It speeds decode only once SHA-775's speculative decoding exists.

## Open questions

- **Is Inkling's KV cache BF16 in vLLM's recipe, and are pass-2 and pass-3 caches separate there too?** The 4K and 32K
  totals above assume BF16 and separate caches. Decision experiment: read vLLM's `inkling2` model file and KV spec, then
  compare against the nsys profile the oracle saves (tasks.md 5.4).
- **Does the oracle's transformers path quantize activations for the NVFP4 experts, as the checkpoint's
  `required_activation_quantization` says?** If HF runs W4A16 while vLLM runs W4A4, the bar and the reference differ
  numerically. Decision experiment: compare HF and vLLM top-1 agreement on the fixed prompt set before agents start.
- **Does the accepted engine keep Inkling's 966 padding logits out of selection and normalization?** It must, whether
  or not the padding rows are zero (see "Padded vocabularies" above). Decision experiment: a crafted step where every
  real logit is negative; greedy must return a token below 200,058, and the log-probabilities over the real rows must
  match transformers'.
