# kernel-planning Specification

## Purpose

Turns a `ModelSpec` plus the GB10 target model into concrete per-shape decisions (`src/plan.rs`,
`src/target.rs`): which linear layers exist, how each decode GEMV and prefill GEMM is launched,
how decode attention is split, how RMSNorm is threaded, and what the model costs in memory and
decode bandwidth. Every number comes from the config or `target.rs`; nothing is tuned per model.

## Requirements

### Requirement: The GB10 target model is the only source of hardware limits

The planner SHALL take hardware limits only from the `GB10` target: arch `sm_121a`, 48 SMs,
1024 threads per block, 1536 threads and 65,536 registers per SM, 101,376 B dynamic shared memory
per block after opt-in, 102,400 B per SM, 24 MiB L2, 273 GB/s nominal and 235 GB/s planning
bandwidth, and 114 GiB usable unified memory.

#### Scenario: No tile exceeds the shared-memory limit
- **WHEN** either example config is planned
- **THEN** every prefill tile's shared memory and the attention kernel's shared memory are at most 101,376 B

### Requirement: Linear layers are derived from the architecture

The planner SHALL emit a fused `qkv_proj` (N = q_dim + 2*kv_dim, K = hidden) and `o_proj`. Dense
models SHALL get a fused `gate_up_proj` (N = 2*intermediate) and `down_proj`. MoE models SHALL get
a BF16 `router` (N = experts), `expert_gate_up` and `expert_down` with copies = expert count and
active = experts per token, plus `shared_gate_up`/`shared_down` when shared experts exist. An
`lm_head` GEMV (N = vocab) is always planned in BF16.

#### Scenario: Llama gate/up
- **WHEN** Llama 3.1 8B is planned
- **THEN** `gate_up_proj` has N = 28672 and K = 4096

### Requirement: Decode GEMV grids keep DRAM busy across all SMs

Each BF16 decode GEMV SHALL use 8 warps per block and choose rows-per-warp as the first of 4, 2, 1
that divides N and still yields at least 4 blocks per SM (192 blocks); otherwise 1. The activation
vector SHALL be staged in shared memory (2*K bytes). When 2*K exceeds the 101,376 B per-block limit
(K above 50,688) the plan SHALL still record the GEMV but SHALL add a note naming it, its K and its
shared-memory need; codegen then leaves it `planned` (see kernel-codegen).

#### Scenario: lm_head
- **WHEN** Llama 3.1 8B's `lm_head` (N = 128256) is planned
- **THEN** it uses 4 rows per warp and a grid of 4008 blocks

#### Scenario: Activation vector too large to stage
- **WHEN** a dense config with `hidden_size` 16384 and no `intermediate_size` is planned (down_proj K = 65536)
- **THEN** the plan notes that `gemv down_proj` needs 131072 B, above the 101376 B limit

### Requirement: Prefill tiles are chosen by a legal-configuration search

For each single-copy linear but `lm_head` at the planned prompt length, the planner SHALL search
BM in {64, 128}, BN in {64, 128, 256}, BK in {32, 64} and stages in {2, 3, 4}; discard any
configuration whose padded multi-buffered BF16 tiles exceed the shared-memory limit, whose thread
count exceeds 1024, that fits zero CTAs per SM, or whose BK does not divide K; and keep the highest
score, the product of wave efficiency, padding efficiency, tile intensity (capped at 4/3) and a
pipelining factor.

#### Scenario: Llama prefill tile
- **WHEN** Llama 3.1 8B is planned with a 2048-token prompt
- **THEN** `qkv_proj` gets a 128x256x32 tile with 3 stages, 8 warps of 64x64 and 92160 B of shared memory

#### Scenario: Wave efficiency outranks tile intensity
- **WHEN** Qwen3-30B-A3B's `expert_down` (M = 128, N = 2048) is planned
- **THEN** it gets a 64x64 tile, not the higher-intensity 128x128 that would fill only 16 of 48 SMs

### Requirement: MoE expert tiles use the average tokens per expert

MoE expert linears SHALL be tiled at M = prompt tokens * experts per token / experts (at least 1).

#### Scenario: MoE grouped GEMM M
- **WHEN** Qwen3-30B-A3B is planned with a 2048-token prompt
- **THEN** `expert_gate_up` is tiled for M = 128

### Requirement: Decode attention splits fill the GPU

Decode attention SHALL use 8 warps per CTA, one CTA per (kv_head, split), with
splits = ceil(2*48 / kv_heads) clamped to [1, max(1, floor(ctx/256))], so every context length,
including those below 256 tokens, gets at least one split; and shared memory
warps * group * (head_dim + 2) * 4 bytes.

#### Scenario: Short contexts
- **WHEN** Llama 3.1 8B (8 KV heads) is planned at contexts of 128, 255, 256 and 512 tokens
- **THEN** it gets 1, 1, 1 and 2 splits

#### Scenario: Grids for the examples
- **WHEN** both examples are planned at a 32768-token context
- **THEN** Llama gets 8x12 CTAs and Qwen3-30B-A3B gets 4x24, both at least 48

### Requirement: The budget reports memory fit and a decode bandwidth ceiling

The budget SHALL count weights as all linear copies per layer times layers, plus a BF16 embedding,
plus a BF16 `lm_head` unless embeddings are tied; the KV cache as BF16 at the planned context. It
SHALL report whether weights plus KV fit in usable memory, and a decode ceiling equal to the
planning bandwidth divided by bytes read per token (active weights, `lm_head`, and the whole KV
cache at the planned context).

#### Scenario: Llama 3.1 8B at 32K
- **WHEN** Llama 3.1 8B BF16 is planned at a 32768-token context
- **THEN** weights are about 15.0 GiB, decode reads about 19.3 GB per token, and the ceiling is about 12.2 tok/s

### Requirement: Correctness gaps are reported as plan notes

The plan SHALL include a note when `qk_norm` or `qkv_bias` is set (output is wrong until the feature
is generated), when head_dim is not a multiple of 32, when hidden is not a multiple of 8, when
weights are NVFP4, when weights plus KV exceed one Spark, when a GEMV's staged activation vector
exceeds the shared-memory limit, and the MoE tokens-per-expert used for grouped tiles.

#### Scenario: Qwen3 note
- **WHEN** Qwen3-30B-A3B is planned
- **THEN** the notes mention q_norm/k_norm, and Llama 3.1 8B's notes do not

### Requirement: Hybrid models are planned as one op per distinct kernel

For a hybrid model the planner SHALL emit one op class per distinct shape and format, each with its
shape, weight format, instances per decode token and bytes per token, instead of one entry per
layer. Layers of one module class in different formats SHALL be separate op classes, each counted
at its own size, and projections SHALL fuse only where their formats match. Prefill tiles SHALL NOT
be planned for hybrid models yet.

#### Scenario: One layer in a different format
- **WHEN** layer 0's `in_proj_qkv` is BF16 and the other 35 are MXFP8
- **THEN** `gdn_in_proj_qkv` is MXFP8 ×35 and `gdn_in_proj_qkv_bf16` is BF16 ×1, `gdn_in_proj_z`, `gdn_in_proj_a` and `gdn_in_proj_b` are MXFP8 ×36, and `qsa_in_proj` still fuses

#### Scenario: Shared expert up projection left in BF16
- **WHEN** the 48 shared-expert `up_proj` entries are removed from the map
- **THEN** `shared_gate` (MXFP8 ×48) and `shared_up` (BF16 ×48) replace `shared_gate_up`, and both budgets grow by 76,185,600 bytes

#### Scenario: Flash Next op classes
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** 24 uniquely named op classes cover HyperConnection, Gated DeltaNet, sparse attention, MoE, PLE and `lm_head`, for example `gdn_in_proj` MXFP8 N=16480 K=2560 ×36, `qsa_in_proj` N=13952 K=2560 ×12 and `hc_down_inject` N=324 K=10240 ×96, and the decode bytes per token are 7.338 GB context-free

### Requirement: The hybrid decode budget counts formats, state and context terms

The hybrid budget SHALL count each linear at its module's format, Gated DeltaNet state read and written, and per step the FP8 KV of the positions the selection returns (min(completed groups, group budget) × compress ratio, plus the trailing tokens) and the scan of each completed group's bf16 indexer key. Resident weights SHALL include every expert copy, the PLE table, the MTP layer, norm and conv filter parameters, and a tied embedding once.

#### Scenario: Flash Next at 32K
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned at a 32768-token context
- **THEN** decode reads 7.338 GB per token context-free and about 7.388 GB at 32K, and resident weights are about 105.4 GB, each within 1% of the checkpoint's header sums

#### Scenario: Short and unaligned contexts
- **WHEN** the context terms are computed for Flash Next at 3, 5, 32,768 and 32,771 tokens
- **THEN** they gather 3, 5, 2,048 and 2,051 tokens and scan 0, 1, 8,192 and 8,192 groups, in each of the 12 sparse-attention layers

### Requirement: Dense plan output is unchanged by hybrid support

The plan JSON of a dense model SHALL NOT gain fields from hybrid support: hybrid-only fields are
omitted when empty.

#### Scenario: Llama and Qwen3-30B-A3B
- **WHEN** `sparkforge plan --json` runs on `configs/llama-3.1-8b.json` or `configs/qwen3-30b-a3b.json`
- **THEN** the output equals the checked-in golden file from before this change

### Requirement: Format lookups are scoped to the language model

Per-layer format lookups SHALL match only language-model module paths, so an entry of another tower
(vision, MTP) with the same layer suffix never sets a text layer's format. `lm_head`, PLE modules
(`ple.<m>`, or `layers.<n>.ple.<m>` with n a configured PLE layer p or p−1) and MTP modules
(`mtp.layers.<n>.<m>`, n below the MTP layer count) SHALL match only at those paths. A tied
`lm_head` SHALL take the embedding's format, which is BF16 unless an entry covers it.

#### Scenario: Vision experts in the map
- **WHEN** the map also lists `model.visual.layers.0.mlp.experts` as MXFP8
- **THEN** the text experts stay NVFP4, the budget is unchanged, and the vision entry is reported as unused

#### Scenario: Auxiliary head in a layer
- **WHEN** the map lists `model.language_model.layers.0.aux_lm_head` as NVFP4
- **THEN** `lm_head` stays BF16, both budgets are unchanged, and the entry is reported as unused

#### Scenario: Auxiliary PLE or MTP path
- **WHEN** the map lists `model.language_model.layers.0.aux.ple.key_proj` or `mtp.layers.0.aux.self_attn.v_proj`
- **THEN** neither budget changes and the entry is reported as unused

#### Scenario: PLE entry at the wrong layer
- **WHEN** the map lists `model.language_model.layers.999.ple.key_proj` as MXFP8
- **THEN** neither budget changes and the entry is reported as unused

#### Scenario: MTP value projection
- **WHEN** the map lists `mtp.layers.0.self_attn.v_proj` as MXFP8 and not `k_proj`
- **THEN** resident weights fall by 1,269,760 bytes and the entry is consumed

#### Scenario: Stale MTP layer index
- **WHEN** the map lists `mtp.layers.999.self_attn.v_proj` as MXFP8
- **THEN** the budget is unchanged and the entry is reported as unused

#### Scenario: Tied embedding in another format
- **WHEN** a tied model's map lists `model.language_model.embed_tokens` as MXFP8
- **THEN** `lm_head` is planned as MXFP8 and the matrix is resident once at MXFP8

#### Scenario: Tied head with its own entry
- **WHEN** a tied model's map lists `embed_tokens` as MXFP8 and `lm_head` as NVFP4
- **THEN** parsing fails naming both entries

#### Scenario: General weight format
- **WHEN** a hybrid plan uses `--format nvfp4` and no entry covers the embedding
- **THEN** the embedding gather stays BF16 at 2 bytes per element

### Requirement: Unused format-map entries are reported

Every mixed-precision map entry that no planner lookup consumes SHALL be reported as a plan note
naming it, so an unfamiliar module path layout never falls back to the default format silently.

#### Scenario: Unknown module path
- **WHEN** the Flash Next map gains an entry `model.decoder.blocks.0.ffn`
- **THEN** the plan notes that entry as not used by the plan

#### Scenario: Second MTP expert entry
- **WHEN** the Flash Next map lists the MTP experts under `mtp.layers.0` and `mtp.layers.48`, and the model has one MTP layer
- **THEN** `mtp.layers.48.mlp.experts` is reported as unused and the budget is unchanged

### Requirement: Formats resolve onto a checkpoint's modules

Given a checkpoint's tensor names, the planner SHALL take each projection's format from the entries covering its exact module, and each group's (routed experts, the PLE table) from its members. Entries covering one module MUST agree; entries covering nothing, or modules no lookup prices, SHALL be reported as unused. MTP indices, one PLE location, single-format groups, every planned module, a tied head and the config SHALL be checked.

#### Scenario: The checkpoint's own map
- **WHEN** the Flash Next plan is built with the checkpoint's tensor names
- **THEN** the budget and ops equal those of the config-only plan, and only `mtp.layers.48.mlp.experts` is unused

#### Scenario: Overlapping entries disagree
- **WHEN** `model.language_model.layers.1.ple.ple_embedding` is MXFP8 and `model.language_model.layers.1.ple.ple_embedding.ngram_embedding` is NVFP4
- **THEN** resolution fails naming both entries and the module they share, while the same entries in one format are accepted

#### Scenario: Alias that names no module
- **WHEN** the map adds `model.language_model.ple_embedding.ngram_embedding` as MXFP8 and the checkpoint's table lives under `layers.1.ple`
- **THEN** the entry is reported as unused and the table keeps its NVFP4 price

#### Scenario: Table split across formats
- **WHEN** one PLE table shard is declared MXFP8 and another is left at the default
- **THEN** resolution fails naming the table and both formats instead of pricing the table at one of them

#### Scenario: Extra MTP index
- **WHEN** the checkpoint holds `mtp.layers.48` modules beside the one configured MTP layer
- **THEN** resolution fails naming the indices instead of letting index 48 reprice layer 0

#### Scenario: Entry for an unplanned tower
- **WHEN** an entry covers the vision tower's experts, which the checkpoint holds
- **THEN** the entry is reported as unused and the text budget is unchanged

#### Scenario: Config from another checkpoint
- **WHEN** the config given with `--checkpoint` differs from that checkpoint's own `config.json`
- **THEN** planning fails instead of resolving one generation's map against another's modules, and the spec is always parsed from the checkpoint's own config

#### Scenario: Invalid shard reference in the index
- **WHEN** the index names a shard by a parent or absolute path, or not by a string
- **THEN** reading its tensor names fails as the loader would, without opening any shard

#### Scenario: Model-level table split across formats
- **WHEN** the PLE lives at model level (`ple.`) and its table has one shard MXFP8 and the rest at the default
- **THEN** resolution fails naming the table

#### Scenario: Non-canonical MTP index
- **WHEN** the checkpoint holds `mtp.layers.00` modules beside `mtp.layers.0`
- **THEN** resolution fails naming `mtp.layers.00`

#### Scenario: Tensors under a projection
- **WHEN** layer 3's `q_proj` has no entry and an observer tensor under it is declared MXFP8
- **THEN** `q_proj` keeps its default price and the observer entry is reported as unused

#### Scenario: Agreeing parent and child entries
- **WHEN** `layers.1.ple.ple_embedding` and its `ngram_embedding` child are both NVFP4
- **THEN** neither entry is reported as unused

#### Scenario: Two PLE locations
- **WHEN** the checkpoint holds an NVFP4 table under `layers.1.ple` and an MXFP8 table at `ple_embedding.ngram_embedding`
- **THEN** resolution fails naming both locations

#### Scenario: Shard entries beside a table scalar
- **WHEN** the table keeps `weight_scale_2` at its own path and the map adds an agreeing NVFP4 entry for `shard_0`
- **THEN** both entries are used, and with per-shard entries only the table is still one format

#### Scenario: Projection only under an observer
- **WHEN** layer 3's `q_proj` tensors are missing and only an observer's tensor under it is declared MXFP8
- **THEN** resolution fails naming `layers.3.self_attn.q_proj`

#### Scenario: Missing module
- **WHEN** a GDN norm, one expert projection, one PLE table shard or an MTP mixer norm is missing
- **THEN** resolution fails naming that module

### Requirement: Lookups agree with and without a checkpoint

Without a checkpoint, an MTP entry SHALL match only a configured layer index spelled as a canonical decimal, as a checkpoint lookup does. A dense head and embedding SHALL take their resolved formats: a tied head is the embedding matrix, resident once.

#### Scenario: Non-canonical MTP index
- **WHEN** the map lists `mtp.layers.00.self_attn.v_proj` as MXFP8 and a plan is built from the config alone
- **THEN** the budget is unchanged and the entry is reported as unused, while `mtp.layers.0.self_attn.v_proj` lowers it

#### Scenario: Tied dense embedding
- **WHEN** a tied Llama 3.1 8B spec is resolved with `model.embed_tokens` as MXFP8
- **THEN** the head GEMV reads MXFP8 bytes and the matrix is resident once at MXFP8

### Requirement: Groups hold exactly their planned members

On resolving a checkpoint, every module under a group SHALL be one the plan prices: experts `0..num_experts` with their three projections and nothing at the experts' own path, and table shards `shard_0..` with no gap, each a module at its exact path (exactly `split_ngram_parts` when configured, at least one otherwise). The shard count SHALL be compared before anything is built per declared shard. Other modules MUST fail, named.

#### Scenario: Extra shard or expert
- **WHEN** the checkpoint adds `shard_128` to the 128-shard table with an agreeing NVFP4 entry, or expert 512 to a 512-expert layer
- **THEN** resolution fails naming the extra module

#### Scenario: Module inside an expert
- **WHEN** the checkpoint adds `layers.0.mlp.experts.0.observer` with an agreeing NVFP4 entry
- **THEN** resolution fails naming the observer

#### Scenario: No shard count and no shards
- **WHEN** `split_ngram_parts` is omitted and the table holds no shards, or shards with a gap in their numbering
- **THEN** resolution fails naming the table, while the complete checkpoint resolves

#### Scenario: Hollow shard or experts-path weight
- **WHEN** a shard holds only an observer's tensor, or a weight sits at `layers.0.mlp.experts` itself
- **THEN** resolution fails naming the shard or the experts path

#### Scenario: Extreme shard count
- **WHEN** `split_ngram_parts` is 4294967295 and the checkpoint holds 4 shards
- **THEN** the check fails promptly saying how many shards are missing, without enumerating them

### Requirement: Each MTP layer has its own formats

Every MTP lookup SHALL be made at one layer index, and the MTP budget and tensor schema SHALL use each layer's own formats, including the shared-expert gate's. The input projections (`mtp.fc_embedding`, `mtp.fc_hidden`) SHALL each be looked up at their exact path and checked and priced at their own format, and the final mixer SHALL be counted once, however many draft layers there are. MTP mixer norms SHALL be priced as BF16, as they are checked.

#### Scenario: Two draft layers in different formats
- **WHEN** a spec with two MTP layers has layer 0's `v_proj` MXFP8 and layer 1's BF16, with tensors to match
- **THEN** the tensor check passes, and only layer 0's projection is priced at MXFP8, with and without the checkpoint

#### Scenario: Shared input projections
- **WHEN** the tiny spec is planned with zero, one and two MTP layers in the same formats
- **THEN** twice the one-layer MTP bytes minus the two-layer bytes equals the FC matrices plus the final mixer, whose norm is 2 bytes per element

#### Scenario: MXFP8 shared-expert gate
- **WHEN** the tiny checkpoint's `mtp.layers.0.mlp.shared_expert_gate` is MXFP8 with tensors to match
- **THEN** the tensor check passes, the resident budget falls by 62 bytes, and the entry is used

#### Scenario: Declared MXFP8 input projection
- **WHEN** the map lists `mtp.fc_embedding` as MXFP8
- **THEN** a BF16 weight without a scale fails the check naming both tensors, and MXFP8 tensors pass and price 3,968 bytes below BF16

### Requirement: Planning against a checkpoint checks modules, not storage formats

Resolving a checkpoint's tensor names for planning SHALL require each planned module to exist, whatever format it is priced at and without format-specific metadata (such as a table's global scale), so a planning override (W4A16, NVFP4) plans against the checkpoint. The tensor check SHALL still require the declared storage formats.

#### Scenario: W4A16 override
- **WHEN** `plan <config> --checkpoint <dir> --format w4a16` runs on a complete hybrid checkpoint
- **THEN** it plans at W4A16, `weights <dir>` passes on the formats the checkpoint declares, and a tensor check with the override spec fails stating that only BF16, MXFP8 and NVFP4 tensors load

#### Scenario: NVFP4 override on a BF16 table
- **WHEN** `plan --checkpoint <dir> --format nvfp4` runs on a checkpoint whose PLE table is BF16 with no global scale
- **THEN** it plans, and `weights <dir>` checks the table as BF16

### Requirement: The PLE module and its table are located independently

The PLE module (`layers.<n>.ple` or `ple`) and its n-gram embedding (under that module, or at the model-level `ple_embedding`) SHALL each be found at exactly one location; two locations for either MUST fail, naming both.

#### Scenario: Sole model-level table
- **WHEN** the projections are under `model.language_model.ple` and the only table is at `model.language_model.ple_embedding.ngram_embedding`
- **THEN** resolution and the tensor check pass, while a second table under `ple.ple_embedding` fails naming both

### Requirement: The table root and expert counts are checked from live names

On resolving a checkpoint, the PLE table's own path MAY hold only its shared `weight_scale_2`, which is never required there; any other tensor there MUST fail, named. Every layer's live expert count SHALL be compared with the declared count before anything is built per declared expert, and a shortfall MUST fail naming the layer and how many experts are missing.

#### Scenario: Matrix at the table root
- **WHEN** the tiny checkpoint adds a `weight` at the table's own path beside its `weight_scale_2`
- **THEN** resolution fails naming it, while a BF16 table with no scalar still plans under an NVFP4 override

#### Scenario: Extreme expert count
- **WHEN** the spec declares 4294967295 experts and the checkpoint holds 4 per layer
- **THEN** resolution fails promptly naming `layers.0.mlp.experts` and 4294967291 missing experts

### Requirement: NVFP4 GEMVs split K until about 20 warps per SM are busy

An NVFP4 GEMV SHALL use 8 warps per block, one 64-row N tile per warp, and a grid of (ceil(N/64/8), S, slots), where slots is the experts per token for a routed-expert linear and 1 otherwise. S SHALL be the smaller of ceil(20 x SMs / (N/64 x slots)) and the cap, then reduced so no split is empty. The cap is the larger of 1 and the smaller of floor(0.95 x 6 x SMs / blocks per split) and floor(K/16/4).

#### Scenario: Flash Next experts
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `expert_gate_up` (N 1280, K 2560, 10 slots) has S = 5 and grid (3, 5, 10), and `expert_down` (N 2560, K 640) has S = 3 and grid (5, 3, 10)

#### Scenario: Qwen3-30B-A3B NVFP4
- **WHEN** `configs/qwen3-30b-a3b.json` is planned with NVFP4 weights
- **THEN** `qkv_proj` has S = 12 and grid (10, 12, 1), `o_proj` has S = 29, `expert_gate_up` has S = 5 and grid (3, 5, 8), and `expert_down` has S = 4 and grid (4, 4, 8)

### Requirement: NVFP4 GEMV plans record their workspace

When S is above 1, an NVFP4 GEMV plan SHALL record its split-K workspace as slots x S x N f32 values and its arrival counters as slots x N/64 u32 values. When S is 1 it SHALL record neither. The plan JSON of a BF16 GEMV SHALL NOT gain these fields.

#### Scenario: Flash Next gate/up workspace
- **WHEN** Flash Next's `expert_gate_up` is planned
- **THEN** its workspace is 10 x 5 x 1280 x 4 = 256,000 bytes and its counters 10 x 20 x 4 = 800 bytes

#### Scenario: Golden BF16 plans
- **WHEN** `sparkforge plan --json` runs on `configs/llama-3.1-8b.json` or `configs/qwen3-30b-a3b.json`
- **THEN** the output equals `tests/golden/*.plan.json` unchanged

### Requirement: Prefill tiles pad shared memory and size warps by tile width

A prefill tile SHALL pad each shared-memory row by 16 bytes. Its warps SHALL each cover 64 rows by
64 columns on 256-wide tiles and 64 by 32 otherwise, with a register budget of 255 and 168 per
thread respectively when counting CTAs per SM.

#### Scenario: Padded tiles
- **WHEN** either example model is planned
- **THEN** every tile's shared memory is stages x (BM + BN) x (BK + 8) x 2 bytes, at most 101,376 B, with (BM / 64) x (BN / warp width) warps

### Requirement: Prefill computes lm_head for the last position only

The planner SHALL NOT plan a prefill GEMM for `lm_head`, and SHALL note that the last prompt
position's logits come from `gemv_lm_head`.

#### Scenario: No lm_head GEMM
- **WHEN** either example model is planned
- **THEN** no `gemm_lm_head` is planned, and the note names `gemv_lm_head`

### Requirement: Prefill tiles are ordered for L2

Each prefill tile SHALL carry `group_n`, the number of N tiles CTAs walk before moving to the next M
tile. It SHALL be 1 (walk M down one weight tile at a time) when the M x K bf16 activations fit in
three quarters of L2; otherwise the most N tiles whose weight tiles plus one wave's A tiles fit
there, or else the group with the smallest such working set, from the target's SM count and L2 size.

#### Scenario: Llama on GB10
- **WHEN** Llama 3.1 8B is planned with a 2048-token prompt
- **THEN** `qkv_proj`, `o_proj` and `gate_up_proj` (16 MiB of activations) walk M, and `down_proj` (56 MiB) uses groups of 4 N tiles

### Requirement: A prefill tile divides N when a legal one does

The planner SHALL prefer tiles whose BN divides N, the only kind the BF16 GEMM is generated for, and
SHALL fall back to the best legal tile only when no BN divides N.

#### Scenario: N = 28800
- **WHEN** a BF16 model has `gate_up_proj` N = 28800 (128 divides it, 256 doesn't)
- **THEN** its tile's BN divides 28800 and `gemm_gate_up_proj` is generated

### Requirement: Prefill attention tiles maximize resident warps, then K/V reuse

A dense plan SHALL carry `prefill_attn`: BLOCK_M 64 or 128 (16 query rows per warp), BLOCK_N 32, 64 or 128, and 2 or 3 stages. A candidate is legal when max(Q tile, K and V stages) with 16-byte row pads, plus 4 bytes per head dimension, fits 101,376 B, and the threads and estimated registers fit. The planner SHALL pick the most resident warps per SM, then the largest BLOCK_M × BLOCK_N / (BLOCK_M + BLOCK_N), then the most stages. A hybrid plan has none.

#### Scenario: head_dim 128
- **WHEN** Llama 3.1 8B or Qwen3-30B-A3B is planned for 2048 prompt tokens
- **THEN** `prefill_attn` is 128 query rows × 64 keys, 2 stages, 8 warps, 70,144 B, grid (32, 16)

#### Scenario: Hybrid model
- **WHEN** Qwen3.8 Flash Next is planned
- **THEN** the plan has no `prefill_attn` and no `attn_prefill` kernel

### Requirement: A prefill GEMM no tile can cover is noted, not planned

When no prefill tile is legal for a linear (no BK of 32 or 64 divides K, or none fits the target's limits), the planner SHALL plan no GEMM for it and add a note naming the linear and K, and SHALL still plan everything else; planning SHALL NOT abort. The note SHALL call for a K-tail GEMM only when neither BK divides K, and SHALL otherwise name the target's limits.

#### Scenario: K = 1000
- **WHEN** Qwen3-30B-A3B is planned with `moe_intermediate_size` 1000
- **THEN** no `expert_down` prefill tile is planned and no `gemm_expert_down` kernel is emitted, `expert_gate_up` keeps its tile, the `expert_down` decode GEMV is planned, a note names `expert_down` and K=1000, and the MoE prefill note says 1 of 2 grouped GEMMs have a tile

#### Scenario: K = 1056
- **WHEN** Qwen3-30B-A3B is planned with `moe_intermediate_size` 1056 (a multiple of 32 but not 64)
- **THEN** `expert_down` gets a prefill tile with BK 32

#### Scenario: Limits, not K, empty the search
- **WHEN** Qwen3-30B-A3B with `moe_intermediate_size` 1056 is planned for a target whose per-block shared-memory limit is 16 KiB (below every candidate tile)
- **THEN** the `expert_down` note names K=1056 and the target's limits, and does not call for a K-tail GEMM, and the MoE prefill note says 0 of 2 grouped GEMMs have a tile

### Requirement: MXFP8 decode GEMVs take one row per warp

An MXFP8 linear with K a multiple of 32 that is not a routed-expert linear SHALL get the MXFP8 GEMV plan: 8 warps per block, 1 row per warp, a grid of ceil(N/8) blocks, and the BF16 activation staged in shared memory (2*K bytes). When 2*K exceeds the per-block shared-memory limit, the plan SHALL note it as for a BF16 GEMV. A routed-expert MXFP8 linear SHALL keep the BF16-shaped plan with no MXFP8 GEMV, because it needs a grouped kernel. The plan JSON of a BF16 GEMV SHALL NOT gain an MXFP8 field.

#### Scenario: Flash Next fused GDN projection
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `gdn_in_proj` (N 16,480, K 2560) is an MXFP8 GEMV with 8 warps, 1 row per warp, a grid of 2060 and 5,120 B of shared memory

#### Scenario: MXFP8 routed experts
- **WHEN** the Flash Next config maps every routed-expert entry to MXFP8
- **THEN** `expert_gate_up` and `expert_down` have neither an NVFP4 nor an MXFP8 GEMV plan

### Requirement: Input projections that share an input are one GEMV

The Gated DeltaNet input projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`) SHALL be one op class `gdn_in_proj`, and the sparse-attention input projections (`q_proj`, `k_proj`, `v_proj`, `indexer.index_qk_proj`) one op class `qsa_in_proj`, over their stacked rows in that order, when in every layer all four share one format that carries no per-tensor scale (BF16 or MXFP8). Otherwise each SHALL be its own class, and the plan SHALL note why.

#### Scenario: Flash Next
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `gdn_in_proj` is N 16,480 (10,240 + 6,144 + 48 + 48) and `qsa_in_proj` is N 13,952 (12,288 + 512 + 512 + 640), and none of their members is an op class

#### Scenario: Members in different formats
- **WHEN** layer 0's `in_proj_qkv` is BF16 and every other GDN input projection is MXFP8
- **THEN** there is no `gdn_in_proj`, its members are separate op classes, and the plan notes that the members of `gdn_in_proj` differ in format

#### Scenario: Members with per-tensor scales
- **WHEN** all four GDN input projections, or all four sparse-attention input projections, are NVFP4 in every layer
- **THEN** that group is not fused, its members keep their own NVFP4 GEMVs and global scales (`gemv_gdn_in_proj_qkv` and `gemv_gdn_in_proj_z` are generated), and the plan notes that the members carry per-tensor scales

### Requirement: A hybrid plan carries a QSA indexer plan its kernels cover

A hybrid plan SHALL carry `qsa_indexer`: index heads, head dim, compress ratio, group budget (budget / ratio), width (budget + ratio - 1), rotary dim, max groups, score CTAs (2 per SM), 256 threads and the select kernel's static shared memory. It SHALL be None when the head dim isn't 128, there are several key heads, the budget doesn't divide, the group budget exceeds 1,024, the rotary dim is odd or too wide, or that memory exceeds min(48 KiB, the target's per-block limit).

#### Scenario: Flash Next
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `qsa_indexer` is 4 heads of 128, ratio 4, 512 groups, width 2,051, rotary dim 64, 65,536 groups, 96 CTAs, and the select kernel declares 39,956 B of shared memory

#### Scenario: Uncovered indexer
- **WHEN** a hybrid config with a 64-wide indexer head is planned
- **THEN** the plan has no `qsa_indexer`

#### Scenario: Select kernel past the shared-memory limit
- **WHEN** Flash Next is planned for a target with 16 KiB per block, or with 24 index heads (50,196 B) on GB10
- **THEN** the plan has no `qsa_indexer`, a note gives the bytes and the limit, and both indexer kernels stay planned

#### Scenario: Dimensions past u64
- **WHEN** the select kernel's shared memory is computed for 2^31 index heads of dim 2^31
- **THEN** it is 2^64 + 37,908 B in debug and release builds, with no panic, and over the limit

### Requirement: MoE models carry a router plan and a layer plan

An MoE plan SHALL carry `moe_router` when its router is a BF16 linear, hidden is a multiple of 8, there are 2 to 1,024 experts and top-k is at most 32: one warp per expert, ceil(experts / 8) CTAs. With it, `moe_layer` SHALL be `Bf16Fused` for BF16 routed experts without a shared expert, `MixedFused` or `Composed` for grouped NVFP4 routed GEMVs with MXFP8 shared GEMVs of the routed width and a BF16 one-row shared gate, and absent otherwise.

#### Scenario: Qwen3-30B-A3B
- **WHEN** `configs/qwen3-30b-a3b.json` is planned
- **THEN** `moe_router` is 128 experts × 2048, top 8, renormalized, 16 CTAs, and `moe_layer` is `Bf16Fused` with 8 slots

#### Scenario: Flash Next
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `moe_router` is 512 experts × 2560, top 10, 64 CTAs, and `moe_layer` is `MixedFused` with 11 slots (10 routed and the shared expert)

### Requirement: HyperConnection mixers run as two kernels

Each BF16 HyperConnection mixer SHALL be planned as two kernels. The down kernel (`hc_down_inject`, or `hc_down_final` for the mixer with no injection rows) SHALL run one CTA of hidden / 8 threads per output row, a grid of (N, 1, 1), with no workspace and no counters. The up kernel (`hc_up`) SHALL have 8 warps per block, one output per warp and a grid of ceil(hidden/8).

#### Scenario: Flash Next mixers
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `hc_down_inject` (N 324) has grid (324, 1, 1) and 320 threads per block, `hc_down_final` (N 320) has grid (320, 1, 1), neither has a workspace or counters, and `hc_up` has grid (320, 1, 1) and 256 threads per block

### Requirement: A HyperConnection kernel is planned only for shapes it compiles

A HyperConnection kernel SHALL get its plan only when the shape meets its preconditions: for the down kernels, hidden a multiple of 256 and at most 8192 (hidden / 8 threads per block, at most 1024), and at most `streams` injection rows; for the up kernel, lowrank a multiple of 8 and at most 512. Otherwise that kernel SHALL stay `planned` with no source.

#### Scenario: Shapes the kernels cannot compile
- **WHEN** the Flash Next config sets `hc_lowrank` to 520, or `hidden_size` to 2688, 8448 or 65536
- **THEN** `hc_up` (for 520), or both down kernels (for 2688, 8448 and 65536), get no HyperConnection plan and stay `planned` with no source, while the other kernels are still generated

#### Scenario: The widest stream a row's CTA takes
- **WHEN** the Flash Next config sets `hidden_size` to 8192
- **THEN** both down kernels get a HyperConnection plan with 1024 threads per block

#### Scenario: A rank only the down kernels take
- **WHEN** the Flash Next config sets `hc_lowrank` to 321
- **THEN** both down kernels (325 and 321 rows) are generated and verified, and `hc_up` stays planned

### Requirement: The mixer's combine and norm are part of its down kernel

The planner SHALL NOT emit separate op classes for the HyperConnection combine and grouped RMSNorm. Each down op class SHALL instead count 4 bytes per residual element per instance for reading and writing the residual state, so the decode budget is the same.

#### Scenario: Flash Next HyperConnection bytes
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** there is no `hc_combine_norm` or `hc_final_norm` op class, and the HyperConnection group reads 1,283.2 MB per token, as before

### Requirement: A mixed MoE layer fuses when its tiles pair

A mixed layer SHALL be `MixedFused` when hidden and the expert width are multiples of 64 and 2 × max(hidden, width) bytes fit a block's shared memory, else `Composed` if its kernels fit. Each launch's routed splits SHALL put about 20 warps per SM on its routed units (gate/up tile pairs, down tiles), with at least 4 K tiles per split. The shared expert SHALL add width + 1 gate/up warps and one down warp per row, 8 warps per CTA.

#### Scenario: Flash Next geometry
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** gate/up has 10 splits of 16 K tiles (125 routed and 81 shared CTAs) and down 3 splits of 14 (150 routed and 320 shared CTAs)

#### Scenario: Composed fallback
- **WHEN** Flash Next is planned with expert width 672
- **THEN** `moe_layer` is `Composed`, and `silu_mul` and `moe_combine` are generated in place of the F9 kernels

### Requirement: MoE kernels are planned only when they fit a block

`moe_router` SHALL be planned only when its staged x (2 × hidden bytes) plus its static shared memory (8 × experts + 8 × ceil(experts / 32) + 4 × warps + 4 × top-k + 16 bytes, rounded up to 16) fit the target's per-block limit. A layer path SHALL be chosen only when every one of its kernels fits: for `Composed`, each of the four GEMVs' staged activation and `moe_combine`'s static reduction. A router or layer left out SHALL get a plan note naming the kernel and its bytes.

#### Scenario: Router past the block limit
- **WHEN** Flash Next is planned for a target with 4 KiB of shared memory per block
- **THEN** there is no `moe_router` and no `moe_layer`, and a note says `moe_router` needs 9,440 B (5,120 B for x, 4,320 B static)

#### Scenario: Composed kernel past the block limit
- **WHEN** Flash Next is planned with expert width 4,768 for a target with 9,440 B per block (the router's need)
- **THEN** there is no `moe_layer`, a note says the composed layer needs 9,536 B for `gemv_shared_down`, and with 9,536 B per block the layer is `Composed` with all seven kernels within the limit

#### Scenario: BF16 fused at the block limit
- **WHEN** Qwen3-30B-A3B is planned for targets with 12,288 B and 12,287 B per block
- **THEN** the first plans a `Bf16Fused` layer whose `moe_down` stages 12,288 B, and the second has no layer and a note that the BF16 fused layer needs 12,288 B for `moe_down`

### Requirement: MoE shared-memory needs do not wrap

The MoE layer planner SHALL compute each kernel's shared memory per block in 64 bits, so a need of 2^32 bytes or more is rejected with a note rather than wrapped.

#### Scenario: BF16 fused past u32
- **WHEN** Qwen3-30B-A3B is planned with top-k 32 and expert width 2^26, so `moe_down` stages 2^32 bytes
- **THEN** there is no `moe_layer` and a note says the BF16 fused layer needs 4,294,967,296 B for `moe_down`

### Requirement: Gated DeltaNet layers run as two kernels

A hybrid plan SHALL include a Gated DeltaNet plan when its shapes fit the kernels: a key head of 128, a value head a multiple of 16 of at most 256, conv kernel 4, value heads a multiple of key heads, and a generated fused MXFP8 `gdn_in_proj`. The plan SHALL put the conv in that GEMV's epilogue and give `gdn_recurrence` one CTA of 16 warps per value head. Otherwise those ops SHALL stay `planned`.

#### Scenario: Flash Next GDN plan
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** the plan has 16 key and 48 value heads of 128, 10,240 conv rows of 16,480, 48 CTAs of 16 warps, a sigmoid gate, a 3,145,728-byte state and a 61,440-byte conv state

#### Scenario: Shapes the kernels do not cover
- **WHEN** the Flash Next config sets a key head of 64, a value head of 136, conv kernel 3 or 40 value heads, or layer 0's `in_proj_qkv` is BF16
- **THEN** there is no GDN plan, `gdn_conv1d`, `gdn_recurrence` and `gdn_gated_norm` stay `planned` op classes, and `gemv_gdn_in_proj` has no conv epilogue

### Requirement: The conv and gated norm are part of the GDN kernels

When the GDN plan exists, the planner SHALL NOT emit `gdn_conv1d` or `gdn_gated_norm`. Their bytes SHALL be added to `gdn_in_proj` and `gdn_recurrence`, so the decode budget is the same.

#### Scenario: Flash Next GDN bytes
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `gdn_in_proj` counts 36 x (its MXFP8 weights + 204,800 conv bytes), `gdn_recurrence` 36 x (6,291,456 + 512) bytes, and the decode bytes stay 7.338 GB context-free

### Requirement: BF16 storage is a run option

BF16 storage SHALL be `checkpoint`, `bf12` or `auto`, and no storage option SHALL mean `auto`. `bf12` packs every
eligible linear into the 12-bit form or fails planning; `auto` packs each eligible linear a 12-bit kernel takes and
keeps the rest in their stored form. Eligible: a hybrid model's BF16 `lm_head` when untied, `hc_down_inject` and
`hc_down_final`. Other linears are unchanged. The plan SHALL list which linears are packed.

#### Scenario: Default
- **WHEN** no storage option is given
- **THEN** storage is `auto`

#### Scenario: Checkpoint storage
- **WHEN** `checkpoint` storage is selected
- **THEN** no linear is packed and the plan is the one the model had before 12-bit storage existed, byte for byte

#### Scenario: A model that is not hybrid keeps its plan by default
- **WHEN** a dense or MoE model (no hybrid mixer, so no eligible linear) is planned with no storage option or with
  `auto`, whether or not it ties `lm_head` to the embedding
- **THEN** its plan is its `checkpoint` plan byte for byte, with no storage note

#### Scenario: A tied head stays BF16
- **WHEN** `bf12` storage is selected, or `auto` storage for a hybrid model, and the model ties `lm_head` to the
  embedding
- **THEN** the head is planned in its stored form and a plan note says why

#### Scenario: Nothing eligible
- **WHEN** `bf12` storage is selected for a model with no eligible linear and no BF16 HyperConnection down linear
- **THEN** planning succeeds, no linear is packed, and a plan note says so

#### Scenario: Flash Next
- **WHEN** Flash Next is planned with `bf12` storage, with `auto` storage, or with no storage option
- **THEN** `lm_head`, `hc_down_inject` and `hc_down_final` are packed, `hc_up` and every other linear are not, and a plan note lists the three

### Requirement: A packed linear is budgeted at its packed bytes

A packed linear's decode bytes per token SHALL be its packed rows plus its row table (1.5 bytes per weight plus 8
bytes per row), and its memory SHALL also count the escape table. The decode estimate SHALL use those bytes.

#### Scenario: Flash Next head
- **WHEN** Flash Next is planned with `bf12` storage
- **THEN** `lm_head` reads 955.5 MB per token (248,320 rows of 3,840 bytes plus 8 bytes each) in place of 1,271.4 MB

#### Scenario: Launch shape
- **WHEN** a linear is packed
- **THEN** its GEMV keeps the BF16 plan's grid, warps per block and rows per warp

### Requirement: A down linear the 12-bit kernel cannot take fails bf12 planning

With `bf12` storage, a BF16 HyperConnection down linear that the 12-bit down kernel cannot take (a mixer of other
than 4 streams, or a shape that gets no down kernel) SHALL fail planning, naming the linear, whatever else is or is
not eligible.

#### Scenario: A mixer the 12-bit down kernel does not support
- **WHEN** `bf12` storage is selected for a hybrid model whose mixer has a stream count other than 4
- **THEN** planning fails, naming the linear and the stream count

#### Scenario: A tied head and an unsupported mixer
- **WHEN** `bf12` storage is selected for a hybrid model that ties `lm_head` to the embedding and whose mixer has 2 streams
- **THEN** planning fails, naming the down linear and the stream count, although the head alone would leave nothing eligible

#### Scenario: A mixer shape with no down kernel
- **WHEN** `bf12` storage is selected for a hybrid model of 4 streams whose hidden size is not a multiple of 256
- **THEN** planning fails, naming the linear and its hidden size

### Requirement: A packed HyperConnection down linear is budgeted at its packed bytes

A packed `hc_down_inject` or `hc_down_final` SHALL count 1.5 bytes per weight plus 8 bytes per row as its weight
bytes per launch, on top of the residual state bytes its kernel reads and writes, and its memory SHALL also count
its escape tables. Its kernel SHALL keep the BF16 plan's grid and threads per block.

#### Scenario: Flash Next down kernels
- **WHEN** Flash Next is planned with `bf12` storage
- **THEN** `hc_down_inject` reads 4,979,232 weight bytes per launch (324 rows of 15,360 bytes plus 8 bytes each) in place of 6,635,520, `hc_down_final` 4,917,760 in place of 6,553,600, and the two together 482.9 MB per token in place of 643.6 MB

#### Scenario: Launch shape
- **WHEN** the down linears are packed
- **THEN** each keeps one block of `hidden / 8` threads per output row

### Requirement: W4A4 routed experts get a grouped prefill plan

When a model's routed-expert linears are NVFP4 with static activation scales (`Nvfp4`, not `Nvfp4WeightOnly`) and both the hidden width and the expert width are multiples of 128, the planner SHALL record one grouped prefill plan per model for `gemm_moe_gate_up_fp4` and `gemm_moe_down_fp4`, with BN = BK = 128, 8 warps, and a block size of 64 or 128 rows.

#### Scenario: Flash Next
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** the plan has a grouped prefill plan for 512 experts, top-10, `gate_up` N = 1,280 and K = 2,560, `down` N = 2,560 and K = 640

#### Scenario: Weight-only experts
- **WHEN** a model's routed experts are `Nvfp4WeightOnly`
- **THEN** no grouped prefill plan is recorded, and the plan notes that its routed experts have no activation scale for W4A4 prefill

#### Scenario: Width that does not tile
- **WHEN** a W4A4 model's expert width is 704
- **THEN** no grouped prefill plan is recorded, and a note names the expert width and the 128 it must divide by

### Requirement: The grouped plan's block rows follow the average rows per expert

The grouped prefill plan SHALL use BM = 128 rows when the planned prompt tokens times experts per token, divided by the number of experts, is at least 256, and BM = 64 otherwise.

#### Scenario: Flash Next at two chunk sizes
- **WHEN** Flash Next is planned with 16,384 prompt tokens, and again with 4,096
- **THEN** the first plan has BM = 128 (320 rows per expert on average) and the second BM = 64 (80)

### Requirement: The grouped plan fits two blocks on an SM

A grouped prefill GEMM block's shared memory SHALL be at most half the target's shared memory per SM less the 1,024 bytes reserved per block, and at most the per-block limit. A kernel that streams its rows SHALL use the most stages among 2, 3 and 4 that fit, with `gate_up`'s epilogue (BM × 68 f32) as a floor on its bytes. The plan SHALL record each kernel's bytes. When 2 such stages do not fit, no grouped plan SHALL be recorded and a note SHALL say why.

#### Scenario: GB10
- **WHEN** Flash Next is planned for GB10 with 16,384 prompt tokens, and again with 4,096
- **THEN** `gate_up` gets 2 stages, 43,008 bytes, in the first plan and 3 stages, 46,592 bytes, in the second, and `down` gets 2 stages, 43,776 bytes, in both, all within the 50,176 bytes that let two blocks share an SM

#### Scenario: Smaller target
- **WHEN** the same model is planned for 16,384 tokens on a target with 40,960 bytes per block and GB10's 102,400 bytes per SM
- **THEN** no grouped plan is recorded, and a note names the 43,008 bytes 2 stages need and the 40,960-byte limit

#### Scenario: Smaller target, 4K chunk
- **WHEN** the same model is planned for 4,096 tokens on a target with 40,960 bytes per block and GB10's 102,400 bytes per SM
- **THEN** the grouped kernels get BM = 64 and 2 stages, 31,232 bytes, and `down` streams its rows

#### Scenario: Smaller SM
- **WHEN** the same model is planned for 4,096 tokens on a target with 49,152 bytes per SM and GB10's 101,376 bytes per block
- **THEN** no grouped plan is recorded, and a note names the 31,232 bytes 2 stages need and the 23,552 bytes each of two blocks may take

### Requirement: The grouped grid is bounded without reading the route table

The grouped plan SHALL bound the M-tiles of a chunk of T tokens as floor(T x k / BM) + min(E, T x k), where k is experts per token and E is the number of experts, so a launch needs no device-to-host read of the route table. Blocks past the table's tile count SHALL exit without writing.

#### Scenario: Flash Next 16K chunk
- **WHEN** the grid is sized for 16,384 tokens at BM = 128
- **THEN** it allows 1,280 + 512 = 1,792 M-tiles

### Requirement: The grouped plan's M-tile bound fits CUDA's grid height

The M-tile bound is the grouped GEMMs' grid height, so a chunk whose bound exceeds 65,535 SHALL get no grouped plan and a note naming the bound.

#### Scenario: Largest Flash Next chunk
- **WHEN** Flash Next is planned for 832,307 and for 832,308 tokens
- **THEN** the first plan's bound is 65,535, and the second gets no grouped plan and a note naming 65,536 M-tiles

### Requirement: The down kernel's N groups keep the accumulator slice in L2

The grouped `down` plan SHALL group G of the hidden width's 128-column N-tiles, where G is the largest divisor of hidden / 128 for which the BF16 accumulator slice, T x G x 128 x 2 bytes, is at most half the target's L2 when `down` streams its rows. When `down` is stationary, the slice SHALL be at most a third of the L2 and G at most 5. When no divisor fits, G SHALL be 1. Every M-tile SHALL run for one group before any M-tile starts the next group.

#### Scenario: Flash Next at two chunk sizes on GB10
- **WHEN** the group is sized for 16,384 tokens, and again for 4,096 tokens (hidden 2,560, so 20 N-tiles; L2 24 MiB)
- **THEN** G is 2 for the first (8 MiB) and 5 for the second (5 MiB)

#### Scenario: Flash Next at 2,048 and 8,192 tokens on GB10
- **WHEN** the group is sized for 2,048 tokens, and again for 8,192 tokens
- **THEN** G is 5 for the first, the longest walk, though 10 N-tiles would be 5 MiB, and 4 for the second (8 MiB)

#### Scenario: Streamed rows
- **WHEN** Inkling 2 mini's group is sized for 16,384 tokens on GB10 (hidden 2,304, so 18 N-tiles)
- **THEN** G is 3, a 12 MiB slice

#### Scenario: One tile over half the L2
- **WHEN** Flash Next is planned for 49,152 and for 49,153 tokens on GB10
- **THEN** G is 1 for both: one tile's slice is exactly 12 MiB for the first and over it for the second, which still gets a grouped plan

#### Scenario: One tile over a third of the L2
- **WHEN** Flash Next is planned for 32,768 and for 32,769 tokens on GB10
- **THEN** G is 1 for both: one tile's slice is exactly 8 MiB for the first and over it for the second, which still gets a grouped plan

### Requirement: Auto storage keeps a linear no 12-bit kernel takes in its stored form

With `auto` storage, an eligible linear that `bf12` storage would fail planning on SHALL keep its stored BF16 form
and its BF16 kernel, and a plan note SHALL name the linear and the reason. Every other eligible linear SHALL be
packed as under `bf12`, so a model `bf12` plans in full gets the same plan under `auto`.

#### Scenario: A head width with no 12-bit layout
- **WHEN** `auto` storage is selected for a hybrid model with an untied BF16 `lm_head` whose K is not a multiple of 512
- **THEN** planning succeeds, `lm_head` keeps its BF16 GEMV, and a plan note names `lm_head` and its K

#### Scenario: A mixer the 12-bit down kernel does not support
- **WHEN** `auto` storage is selected for a hybrid model whose mixer has a stream count other than 4
- **THEN** planning succeeds, the down linears keep the BF16 down kernel, and a plan note names them and the stream count

#### Scenario: A mixer shape with no down kernel
- **WHEN** `auto` storage is selected for a hybrid model of 4 streams whose hidden size is not a multiple of 256
- **THEN** planning succeeds, the down linears keep their stored form, and a plan note names them and the hidden size

#### Scenario: Flash Next under auto is Flash Next under bf12
- **WHEN** Flash Next is planned with `auto` storage and with `bf12` storage
- **THEN** the two plans are byte for byte the same apart from the storage name in their notes

#### Scenario: Explicit bf12 stays strict
- **WHEN** `bf12` storage is selected for a model that `auto` plans with a kept linear
- **THEN** planning fails as before, naming the linear

### Requirement: Verify widths are a plan option

The plan SHALL take a set of verify widths. A width is a number M of activation rows that one decode kernel launch
computes, from 2 to 8.

- The set SHALL be given by `--verify-rows` on `plan`, `generate` and `verify`, as comma-separated integers.
- The plan SHALL sort the set and remove duplicates.
- A width outside 2..8 SHALL be rejected with an error naming it.

#### Scenario: Widths normalized
- **WHEN** `--verify-rows 8,5,5,4` is given
- **THEN** the plan records the widths 4, 5 and 8

#### Scenario: Width out of range
- **WHEN** `--verify-rows 9` is given
- **THEN** planning fails with an error naming width 9 and the range 2..8

### Requirement: A plan without verify widths is unchanged

With no verify widths given, the plan JSON SHALL NOT contain a verify-width field, and every plan, generated source and
cache key SHALL be byte-identical to the same config planned before this option existed.

#### Scenario: No widths
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned without `--verify-rows`
- **THEN** the plan JSON and the cache key equal those of the same config planned before verify widths existed

### Requirement: Every decode GEMV class has a plan at each verify width

For each verify width M, the plan SHALL contain a variant of each of the following decode kernels that has an M = 1
plan:

- every BF16 GEMV, including one the plan stores in the 12-bit form;
- every MXFP8 GEMV;
- every dense NVFP4 GEMV;
- the HyperConnection down and up kernels;
- the MoE router;
- the mixed MoE layer's gate/up and down kernels;
- the GDN recurrence.

Each variant SHALL record M, its grid and its shared-memory bytes.

#### Scenario: Flash Next at M = 5
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned with `--verify-rows 5`
- **THEN** `gdn_in_proj`, `lm_head`, the three HyperConnection kernels, `moe_router`, both mixed MoE kernels and `gdn_recurrence` each have a width-5 variant

### Requirement: A width variant records the bytes it reads

A dense variant's weight bytes SHALL equal its M = 1 kernel's weight bytes, because each weight is read once for all M
rows. For a linear stored in the 12-bit form these are the packed bytes. A routed-expert variant SHALL record its bytes per distinct expert, together with the largest possible distinct
count U_max = min(M × experts per token, experts per layer).

#### Scenario: Flash Next bytes at M = 5
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned with `--verify-rows 5`
- **THEN** each dense variant's weight bytes equal its M = 1 kernel's
- **AND** the MoE variants record U_max 50

#### Scenario: Flash Next at M = 8
- **WHEN** the same config is planned with `--verify-rows 8`
- **THEN** the MoE variants record U_max 80

### Requirement: A row's reduction does not depend on the verify width

A variant's per-row reduction SHALL be the same as the M = 1 kernel's for that row:

- the same K-split count and split boundaries;
- the same lane slicing of K;
- the same rows-of-a-warp reduction.

The K-split of an NVFP4 GEMV, and of each expert of the mixed MoE layer, SHALL be computed once per linear and used at
every width. Rows per warp MAY differ by width.

#### Scenario: NVFP4 split fixed
- **WHEN** a dense NVFP4 GEMV is planned with M = 1 and with verify widths 4, 5 and 8
- **THEN** every width records the same split count and K tiles per split as M = 1

### Requirement: Width variants respect shared-memory and register limits

A staged variant takes M × 2 × K bytes of shared memory for its M activation rows.

- When that exceeds the per-block shared-memory limit, the plan SHALL still record the variant, SHALL add a note naming
  it, its width and its bytes, and codegen SHALL leave it `planned`.
- A BF16 variant, in either storage form, SHALL start from the first of 4, 2, 1 rows per warp that meets both of these:
  - it satisfies the M = 1 grid rule;
  - rows per warp × M is at most 16.

#### Scenario: Largest Flash Next staging
- **WHEN** `lm_head` (BF16, K 2,560) is planned at width 8
- **THEN** it stages 40,960 B, which fits the 101,376 B limit, and it has no shared-memory note

#### Scenario: lm_head at width 8
- **WHEN** Flash Next's `lm_head` is planned at width 8
- **THEN** its variant uses 2 rows per warp (2 × 8 = 16 accumulators)

#### Scenario: 12-bit lm_head at width 5
- **WHEN** Flash Next is planned with `--bf16-storage bf12 --verify-rows 5`
- **THEN** `lm_head` has a width-5 variant in the 12-bit form, with the packed bytes of its M = 1 kernel

### Requirement: An MXFP8 width variant reads x directly where staging costs occupancy

An MXFP8 width variant without the 64-row block SHALL read its activation rows through L1 and L2, with no dynamic shared memory and no
staging barrier, when M × 2 × K bytes plus the 1,024 B reserved per block would fit fewer than 3 CTAs in an SM's shared memory. It SHALL
stage them whole otherwise. The plan SHALL record on a variant that it reads x directly or stages it in tiles, and nothing for one staged whole.

#### Scenario: gdn_in_proj at widths 6 and 7
- **WHEN** Flash Next is planned with `--verify-rows 6,7`
- **THEN** `gdn_in_proj`'s width-6 variant stages 30,720 B (3 CTAs per SM) and its width-7 variant reads x directly

#### Scenario: gdn_out_proj at width 8
- **WHEN** Flash Next is planned with `--verify-rows 8`
- **THEN** `gdn_out_proj`'s width-8 variant stages x in tiles, where whole staging would take 98,304 B and fit 1 CTA per SM

### Requirement: A 12-bit width variant keeps the M = 1 kernel's CTAs per SM

After the rows-per-warp rule above, a width variant in the 12-bit form SHALL take the next smaller allowed rows per
warp while the planner's register table for the 12-bit width kernel (nvcc counts) fits it in fewer CTAs per SM than
the 12-bit M = 1 kernel, unless shared memory holds every allowed choice to the same number. The plan SHALL add a
note naming the variant, both rows-per-warp values and their CTAs per SM.

#### Scenario: 12-bit lm_head at width 4
- **WHEN** Flash Next is planned with `--bf16-storage bf12 --verify-rows 4`
- **THEN** `lm_head`'s width-4 variant uses 2 rows per warp, and the plan has a note that it moved from 4
- **AND** planned with `--bf16-storage checkpoint`, `lm_head`'s width-4 variant keeps 4 rows per warp

### Requirement: A grouped prefill plan carries a MoE-layer prefill plan

When a model has a grouped W4A4 prefill plan, a BF16 router, a BF16 shared-expert gate of one row and an MXFP8 shared expert, its plan SHALL also hold a MoE-layer prefill plan for the same T. That plan holds a BF16 GEMM tile for the router (N = experts, K = hidden) from the legal-configuration search at M = T, and the MXFP8 prefill GEMM plans of shared gate·up and down. Otherwise the plan SHALL carry a note naming what is missing.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens
- **THEN** its MoE-layer prefill plan holds a BF16 tile for 512 × 2,560 and the MXFP8 plans for 1,280 × 2,560 and 2,560 × 640 at M = 16,384, each fitting 101,376 B of shared memory

#### Scenario: Router stored in another format
- **WHEN** a model with a grouped prefill plan stores its router in MXFP8
- **THEN** it gets no MoE-layer prefill plan, and a note names the router and its format

#### Scenario: Shared expert without an MXFP8 prefill GEMM
- **WHEN** a model with a grouped prefill plan has a shared down projection that gets no MXFP8 prefill GEMM plan
- **THEN** it gets no MoE-layer prefill plan, and a note names that projection

### Requirement: The MoE-layer prefill plan keeps its tiles out of the dense GEMM list

The router's tile SHALL belong only to the MoE-layer prefill plan. The plan's BF16 prefill GEMM list, and the MXFP8 GEMMs `gemm_<linear>` of the shared-expert linears, SHALL stay as they are without that plan.

#### Scenario: Flash Next's MXFP8 linears
- **WHEN** Flash Next is planned for 16,384 prefill tokens
- **THEN** its BF16 prefill GEMM list is empty, the plan notes that prefill for the model is not wired yet, and the shared expert has one prefill GEMM for each of gate·up and down, the MXFP8 `gemm_shared_gate_up` and `gemm_shared_down`

### Requirement: The MoE-layer prefill plan routes in blocks of 32 tokens

The routing kernels SHALL split a chunk into blocks of 32 tokens. The plan SHALL record the block count for T, ceil(T / 32), and the per-block expert counts that need: block count × experts u32 values.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens
- **THEN** the plan records 512 route blocks and 262,144 per-block counts

### Requirement: The MoE-layer prefill plan sizes the layer's scratch

The plan SHALL give the bytes of each scratch buffer for T tokens:
- f32 logits, T × experts;
- top-k ids and weights, T × k each;
- the per-block counts;
- the route table (rows, slot rows, M-tile entries for the plan's M-tile bound, and the tile count);
- the shared expert's f32 gate, one per token;
- the E4M3 values and scale bytes of the quantized x and of the quantized shared activation.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens
- **THEN** the scratch includes 33,554,432 B of logits, 65,536 B of shared gates, 41,943,040 + 1,310,720 B of quantized x and 10,485,760 + 327,680 B of quantized activations, and route-table space for 1,792 M-tiles, and no BF16 rows of the shared expert

### Requirement: MXFP8 linears get a prefill GEMM plan

For every linear stored in MXFP8 as one matrix (not routed experts) with K a multiple of 128 and N a multiple of 8, the planner SHALL record a prefill GEMM plan of 128 x 128 x 64 tiles, 2 stages and 8 warps, with `scale_bytes`, the bytes of a row's block scales per copy (16 when K is a multiple of 512, else 4), its shared-memory bytes and its blocks per SM: at most 2, and no more than the target's shared memory, threads and registers allow. N need not be a multiple of the tile.

#### Scenario: Flash Next
- **WHEN** Flash Next is planned for 16,384 prefill tokens on GB10
- **THEN** `gdn_in_proj`, `gdn_out_proj`, `qsa_in_proj`, `qsa_o_proj` and `shared_gate_up` each get the tile with 16-byte scale copies and 40,976 bytes, `shared_down` (K = 640) gets it with 4-byte copies and 34,832 bytes, and all six have 2 blocks per SM

#### Scenario: N the tile does not divide
- **WHEN** `gdn_in_proj` (N = 16,480) is planned for 16,384 tokens
- **THEN** its grid is 128 x 129 blocks

#### Scenario: No MXFP8 linear
- **WHEN** Llama 3.1 8B is planned
- **THEN** its plan.json is unchanged and names no MXFP8 GEMM

### Requirement: An MXFP8 linear without a prefill tile is noted

When an MXFP8 linear's shape or the target's limits rule the tile out, the planner SHALL plan no prefill GEMM for it, add a note naming the linear, and still plan everything else.

#### Scenario: Target too small
- **WHEN** Flash Next is planned for a target with 20,000 bytes of shared memory per block
- **THEN** no MXFP8 GEMM is planned, and a note names `gdn_in_proj`

### Requirement: MXFP8 prefill tiles walk N inside an L2 group

Each MXFP8 prefill plan SHALL carry `group_n`, the most N tiles whose E4M3 weight tiles plus the A tiles of one wave spread over them fit half of L2, or, when none fits, the group with the smallest such working set.

#### Scenario: Flash Next on GB10
- **WHEN** Flash Next is planned for GB10
- **THEN** `group_n` is 35 for `gdn_in_proj` and `qsa_in_proj`, 8 for `gdn_out_proj` and `qsa_o_proj`, 10 for `shared_gate_up` and 20 for `shared_down`

### Requirement: The token embedding and PLE get a prefill plan

For a hybrid model whose token embedding and PLE key and value projections are BF16 and whose n-gram table is packed NVFP4, the plan SHALL hold an input prefill plan for the planned T: a BF16 GEMM tile for each projection whose BN divides N, the block counts of the row and apply kernels, and the convolution's taps and dilation. When a format, a width or a tile rules any part out, the plan SHALL hold none of it and SHALL carry a note naming each reason.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens on GB10
- **THEN** its input prefill plan holds tiles for 10,240 × 2,560 and 2,560 × 2,560, 288 apply blocks and 4 taps 3 tokens apart

#### Scenario: BF16 embedding replaced
- **WHEN** a hybrid model's token embedding is stored in another format
- **THEN** it gets no input prefill plan, no input prefill kernel is generated, and a note names the embedding's format

#### Scenario: Dense model
- **WHEN** Llama 3.1 8B is planned
- **THEN** its plan.json is unchanged and names no input prefill plan

### Requirement: A prompt chunk counts the input stages as built

When the plan holds an input prefill plan, the chunk plan SHALL NOT list the token embedding or the PLE as missing a kernel, and SHALL count the PLE's decoded rows, keys, values and new ring rows as scratch that lives for that stage only.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** its missing kernels name neither the token embedding nor the PLE

### Requirement: HyperConnection mixers get a prefill plan

For a hybrid model with 4 residual streams, the plan SHALL hold a mixer prefill plan for the planned T: the token, K and stage counts of the down and up tiles, their shared memory, and whether decode stores the down weights in 12 bits. When the stream count, a width or the target's block limits rule it out, the plan SHALL hold no mixer prefill plan and SHALL carry a note naming each reason.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens on GB10
- **THEN** its mixer prefill plan has down tiles of 128 tokens with one block per SM and up tiles of 128 tokens by 32 columns with two

#### Scenario: Two streams
- **WHEN** a hybrid model has 2 residual streams
- **THEN** it gets no mixer prefill plan, no mixer prefill kernel is generated, and a note names the stream count

#### Scenario: Dense model
- **WHEN** Llama 3.1 8B is planned
- **THEN** its plan.json is unchanged and names no mixer prefill plan

### Requirement: A prompt chunk counts the mixers as built

When the plan holds a mixer prefill plan, the chunk plan SHALL NOT list the HyperConnection mixer as missing a kernel. It SHALL count the norm factors, the partial sums and, with 12-bit down weights or the one pass, one mixer's rebuilt or reordered weights as scratch that lives for one mixer only.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** its missing kernels do not name the HyperConnection mixer, and the mixer's scratch does not set the peak of the chunk's values

### Requirement: Sparse attention gets a prefill plan

For a hybrid model with gated heads of 256, 12 per K/V head, an index of 4 heads of 128 over groups of 4 positions, and MXFP8 prefill GEMMs for both QSA projections, the plan SHALL hold a QSA prefill plan for the planned T: the attention, index and projection widths, and the threads and shared memory of the selection and the attention. When a shape, the number of positions or the target's block limits rule it out, the plan SHALL hold no QSA prefill plan and SHALL carry a note naming each reason.

#### Scenario: Flash Next at 16K
- **WHEN** Flash Next is planned for 16,384 prefill tokens on GB10
- **THEN** its QSA prefill plan has 4 tokens a block, a group budget of 512 and two attention blocks per SM

#### Scenario: Four K/V heads
- **WHEN** a hybrid model has 24 query heads over 4 K/V heads
- **THEN** it gets no QSA prefill plan, no QSA prefill kernel is generated, and a note names the heads

#### Scenario: Dense model
- **WHEN** Llama 3.1 8B is planned
- **THEN** its plan.json is unchanged and names no QSA prefill plan

### Requirement: A prompt chunk counts sparse attention as built

When the plan holds a QSA prefill plan, the chunk plan SHALL NOT list QSA as missing a kernel. It SHALL count the projections' values, the index queries, the rotary table and the group lists as values that live for one QSA stage only.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** its missing kernels do not name QSA, and the QSA stage's values overlap no value live at that stage

#### Scenario: No QSA prefill plan
- **WHEN** the plan holds no QSA prefill plan
- **THEN** QSA is listed as missing, with the compressed keys, the raw key ring, K and V as the state it owes decode

### Requirement: Gated DeltaNet layers have a prompt-chunk plan

A plan with a GDN decode plan, a value head of 128 and a planned prefill GEMM for `gdn_in_proj` SHALL hold a `gdn_prefill`
plan: one CTA per value head, 8 state warps, 8 preparation warps, blocks of 16 tokens, and its shared-memory and
convolution-tail bytes. It SHALL exist only when an input row is a whole number of 16-byte words and the shared memory fits
the target. A GDN model without it SHALL get a note naming the condition that fails.

#### Scenario: Flash Next chunk plan
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `gdn_prefill` has 48 CTAs of 16 warps, blocks of 16 tokens, at most 101,376 bytes of shared memory and a 61,440-byte convolution tail

#### Scenario: A value head the chunk kernel does not cover
- **WHEN** the Flash Next config sets a value head of 64
- **THEN** the GDN decode plan stays, there is no `gdn_prefill` plan, and a note says the chunk kernel needs value heads of 128

#### Scenario: Models without GDN layers
- **WHEN** any other shipped config is planned and emitted
- **THEN** its plan.json and generated source are byte-identical to those before this change

### Requirement: A prompt chunk counts Gated DeltaNet as built

When the plan holds a `gdn_prefill` plan, the chunk plan SHALL NOT list GDN as missing a kernel. It SHALL count the
projections' values, the recurrent layer's output in MXFP8 and one convolution tail per GDN stage as values that live for that stage only.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** no stage is missing a kernel, each GDN stage has a 61,440-byte tail that overlaps no value live at that stage, and no value holds a BF16 copy of a row that an MXFP8 GEMM reads

#### Scenario: No chunk kernel
- **WHEN** the plan has no `gdn_prefill` plan
- **THEN** the chunk plan lists GDN as missing, with `gdn_conv` and `gdn_state` as the state it owes decode

### Requirement: A chunk longer than the positions gets no QSA prefill plan

When the planned prefill tokens exceed the positions the caches hold, the plan SHALL hold no QSA prefill plan and SHALL carry a note naming both numbers.

#### Scenario: Chunk longer than the model's positions
- **WHEN** a hybrid model with 8,192 positions is planned for 16,384 prefill tokens
- **THEN** it gets no QSA prefill plan, and the note names 16,384 tokens and 8,192 positions

#### Scenario: Chunk as long as the positions
- **WHEN** a hybrid model with 16,384 positions is planned for 16,384 prefill tokens
- **THEN** it gets a QSA prefill plan

### Requirement: The shared width must pair whole gate and up tiles

A MoE-layer prefill plan SHALL need a shared expert whose width is a multiple of 64. Otherwise the plan SHALL carry a note naming the width, and hold no MoE-layer prefill plan.

#### Scenario: Shared width of 672
- **WHEN** a model with a grouped prefill plan has a shared expert 672 wide
- **THEN** it gets no MoE-layer prefill plan, and a note names the width 672 and the multiple of 64 it must be

### Requirement: A 4-bit draft head is a plan option

`--draft-head` on `plan`, `emit` and `verify` SHALL add one NVFP4 GEMV named `lm_head_draft`, with `lm_head`'s shape and
BF16 activations, and one variant of it at each verify width. The plan of `lm_head`, its storage and every other kernel
SHALL be the ones planned without the option.

#### Scenario: Without the option
- **WHEN** any config is planned without `--draft-head`
- **THEN** the plan and the generated source are byte-identical to those from before the option existed

#### Scenario: Flash Next
- **WHEN** Flash Next is planned with `--draft-head --verify-rows 5`
- **THEN** the plan holds `lm_head_draft` (248,320 x 2,560) at one row and at width 5, `lm_head` is still in the 12-bit
  form, and every kernel planned without the option is unchanged

### Requirement: The draft head is refused where no copy can be made

The option SHALL be refused, with an error saying why, for a model with no hybrid mixer, a head that is tied to the
embedding or not BF16 in the checkpoint, and a shape that does not divide into 64 x 16 tiles.

#### Scenario: A tied head
- **WHEN** a hybrid model ties `lm_head` to the embedding and is planned with `--draft-head`
- **THEN** planning fails and says the head is tied

#### Scenario: A dense model
- **WHEN** Llama 3.1 8B is planned with `--draft-head`
- **THEN** planning fails and says the copy is planned for hybrid models only

### Requirement: The draft head counts as memory, not as decode bytes

The copy's bytes (9/16 of a byte per weight, and its global scale) SHALL count in the plan's weight memory and in the
largest context that fits. They SHALL NOT count in the bytes a plain decode step reads, and a plan note SHALL state them.

#### Scenario: Flash Next budget
- **WHEN** Flash Next is planned with `--draft-head`
- **THEN** its weight memory grows by 357.6 MB, and its decode bytes per token and tok/s ceiling do not change

### Requirement: The down kernel's activations are stationary where they fit

The grouped plan SHALL record whether a `down` block keeps 64 rows' whole activations in shared memory while it runs every N-tile of its N group. It SHALL do so exactly when that memory, with 2 weight stages, is within the limit that fits two blocks on an SM. Otherwise a `down` block SHALL cover one N-tile and stream its rows' activations with the weights. The launch grid SHALL follow the recorded form.

#### Scenario: Flash Next
- **WHEN** Flash Next (expert width 640) is planned for GB10 with 16,384 prompt tokens
- **THEN** `down` is stationary at 43,776 bytes, with two 64-row blocks for each 128-row M-tile in a launch

#### Scenario: Experts too wide
- **WHEN** Inkling 2 mini (expert width 1,152) is planned for GB10 with 16,384 prompt tokens
- **THEN** 62,208 bytes do not fit, so `down` streams its rows in 2 stages of BM = 128, 43,008 bytes, with one block per N-tile of its group of 3

### Requirement: The one-pass mixer is the prefill plan's default

The mixer prefill plan SHALL use the one-pass combine and down kernel when a block has the shared memory for it: the down tile's, plus a norm factor per token and the sums of squares they come from. Otherwise it SHALL use the exact combine and down kernels and carry a note with the bytes needed. With `--hc-exact` it SHALL use the exact kernels, and nothing else in the plan SHALL change. That option SHALL fail, naming the reason, when the plan has no mixer prefill plan.

#### Scenario: Default
- **WHEN** Flash Next is planned for 16,384 prefill tokens on GB10
- **THEN** plan.json names the one pass, and its down tile needs 90,128 bytes of shared memory

#### Scenario: Exact option
- **WHEN** Flash Next is planned with `--hc-exact`
- **THEN** the combine and down kernels are generated, and the down tile needs 87,568 bytes

#### Scenario: Block too small for the one pass
- **WHEN** a target's blocks have 87,568 bytes of shared memory
- **THEN** the plan holds the exact kernels and a note says that `hc_prefill_combine_down` needs 90,128 bytes

#### Scenario: Dense model
- **WHEN** Llama 3.1 8B is planned with `--hc-exact`
- **THEN** planning fails stating that the model has no HyperConnection mixers

### Requirement: The width-M GDN recurrence records its log bytes

The GDN recurrence's width variant SHALL record the bytes that one token's log entry takes in a layer.

#### Scenario: Flash Next's recurrence log
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned with any verify width
- **THEN** the recurrence variant records 49,344 bytes a token for a layer: for each of 48 value heads one FP32 decay, 128 key values and 128
  update values

### Requirement: An MXFP8 width variant with long rows computes 64 output rows a block

An MXFP8 width variant SHALL run 16 warps of 4 output rows, its activation rows staged 512 columns at a time, when whole staging would fit
fewer than 3 CTAs per SM, K is at least 4,096 and a multiple of 512, N is a multiple of 4, and the grid keeps at least 40 blocks. Any other
MXFP8 width variant, and the fused GDN input projection at any K, SHALL take one row per warp and the M = 1 kernel's warps.

#### Scenario: gdn_out_proj at widths 2, 3 and 8
- **WHEN** Flash Next is planned with `--verify-rows 2,3,8`
- **THEN** `gdn_out_proj` (K 6,144) has 16 warps, 4 rows per warp and a grid of 40 at widths 3 and 8, with 3,072 B and 8,192 B of dynamic shared memory
- **AND** at width 2 it has 8 warps, 1 row per warp and stages 24,576 B whole

#### Scenario: gdn_in_proj at width 8
- **WHEN** Flash Next is planned with `--verify-rows 8`
- **THEN** `gdn_in_proj`'s width-8 variant (K 2,560) has 8 warps and 1 row per warp

### Requirement: A wide HyperConnection down computes two output rows a block

The width variant of a HyperConnection down kernel SHALL compute two output rows per block from width 8, when the low-rank and the injection
row counts are both even, so each block's rows belong to one matrix. Below width 8, or with an odd count, it SHALL compute one.

#### Scenario: Flash Next at widths 7 and 8
- **WHEN** Flash Next is planned with `--verify-rows 7,8`
- **THEN** `hc_down_inject` (324 rows) has a grid of 324 at width 7 and 162 at width 8

### Requirement: The width-M gate/up reserves shared memory for one block per SM

The mixed MoE layer's width-M gate/up plan SHALL request enough dynamic shared memory that only one of its blocks fits on an SM, within
the per-block limit and never less than the activation rows it stages. The width-M down plan SHALL request only what it stages.
A block SHALL stage the rows of every K split, and in down every (group, split), that its warps read.

#### Scenario: Flash Next at width 5
- **WHEN** Flash Next is planned with `--verify-rows 5`
- **THEN** two width-5 gate/up blocks do not fit in one SM's shared memory, and two width-5 down blocks do

#### Scenario: Tiles that do not fill whole blocks
- **WHEN** a mixed MoE layer with hidden 256, expert width 64 and 128 experts is planned with `--verify-rows 2`
- **THEN** both width-2 kernels are planned, and down requests room for 3 (group, split) pairs, the most any 8 consecutive
  warps reach into

### Requirement: The mixer's MXFP8 form is planned where a GEMM reads it

The mixer prefill plan SHALL say that its MXFP8 form is needed when `gdn_in_proj` or `qsa_in_proj` has a planned MXFP8 GEMM, under its plain name or with a format suffix, and the chunk plan SHALL then size the attention mixer's output in MXFP8: a byte a value and a byte a block of 32. The MoE mixer's output SHALL stay BF16.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** each attention mixer's output takes 43,253,760 bytes and each MoE mixer's 83,886,080

#### Scenario: BF16 projections
- **WHEN** a model's attention and recurrent projections are BF16
- **THEN** its mixer plan does not ask for the form, and `hc_prefill_up_mx8` is not generated

### Requirement: The chunk plan says which streams are tiled

In a plan with the one pass, the chunk plan SHALL mark a mixer's combined streams as tiled when every stage that reads them is an attention or MoE mixer, and SHALL size them for whole 128-token tiles. All other streams SHALL stay in rows, as SHALL every stream that the caller names because something outside the target's stages reads it. With `--hc-exact` every stream SHALL stay in rows.

#### Scenario: Flash Next
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** the streams before the PLE stage and the final mixer's input are in rows, every other mixer's are tiled, and no stream takes more bytes than in rows

#### Scenario: A drafter's taps
- **WHEN** the chunk plan is made for a run with a DFlash2 drafter
- **THEN** the streams of each tapped layer are in rows, and a tap on tiled streams is refused

### Requirement: The chunk plan says which mixers store no streams

In a plan with the one pass, a layer's attention mixer SHALL store no combined streams when the layer's MoE mixer is their only reader. The chunk plan SHALL then hold no buffer for them, and SHALL keep the streams, the block output and the injections that the attention mixer reads intact until the MoE mixer has run. Every other mixer SHALL store its streams, as SHALL the mixers that the caller names because something outside the target's stages reads theirs, and every mixer with `--hc-exact`.

#### Scenario: Flash Next
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** all 48 attention mixers store no streams, and no stage overwrites what the layer's MoE mixer still reads

#### Scenario: A drafter's taps
- **WHEN** the chunk plan is made for a run with a DFlash2 drafter
- **THEN** the attention mixers of the tapped layers store their streams, in rows

### Requirement: Chunk values are placed by size and lifetime

The chunk plan SHALL place its values in the order of their bytes times the stages they live for, largest first, each at the lowest offset that no value alive at the same time takes. At 16,384 tokens the gaps SHALL take less than two block outputs beyond the live peak.

#### Scenario: Flash Next at 16K
- **WHEN** the chunk plan is made for Flash Next at 16,384 tokens
- **THEN** its values take less than 168 MB more than the most that is alive in one stage
