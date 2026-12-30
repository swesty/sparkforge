# Spec Delta

## Purpose

Brings a new model into sparkforge with a bounded loop of coding agents: an oracle records the reference once, agents write only what the planner can't plan, and a fixed judge keeps a change only when it is correct and no slower, measuring candidate code that it runs in a separate GPU container.

## ADDED Requirements

### Requirement: An onboard run ends with a report whatever the outcome

`sparkforge onboard <checkpoint> --config <harness.toml>` SHALL run one bounded run and stop when the engine is accepted and meets the speed bar, or when any limit in the config is reached. Either way it SHALL write `report.md` in the run directory. It SHALL exit zero only when the speed bar was met, or, when the run has no comparable speed bar, when an engine was accepted.

#### Scenario: Speed bar met
- **WHEN** an accepted engine decodes at least as fast as the speed bar at every configured context
- **THEN** the run stops, writes the report and exits zero

#### Scenario: Token limit reached first
- **WHEN** the token limit is reached before any engine is accepted
- **THEN** the run stops the agents, writes a report saying no engine was accepted, and exits non-zero

#### Scenario: No comparable bar
- **WHEN** a run has no speed bar, an engine was accepted, and the wall-clock limit ends the run
- **THEN** it writes the report and exits zero

### Requirement: Run parameters come from one file

`harness.toml` SHALL hold every run parameter: coding endpoint, model, output cap field, and tokenizer or prompt overhead allowance per role, wall-clock, token, dollar and GPU-time limits, each configured model's prices, parallel agents, acceptance tolerances, the ranking's overlap share, speed bar (or `"none"`), baseline retries, bench contexts, sandbox backend and registry use.

#### Scenario: Exact input counts
- **WHEN** `harness.toml` names a tokenizer for the implementer's model
- **THEN** the proxy counts that role's input tokens with it instead of estimating

### Requirement: Run parameters are checked before any work

An unknown key, a missing coding endpoint or limit, a model with neither a tokenizer nor a prompt overhead allowance, or a dollar limit with any configured model lacking an input or output price, MUST stop the run before the oracle starts, naming the key or model.

#### Scenario: Misspelled key
- **WHEN** `harness.toml` contains `wallclock_limit` instead of `wall_clock_limit`
- **THEN** the run exits before the oracle starts, naming `wallclock_limit`

#### Scenario: No limit at all
- **WHEN** neither a token nor a dollar limit is set
- **THEN** the run refuses to start, since nothing would bound the agents' spending

#### Scenario: Dollar limit without prices
- **WHEN** only a dollar limit is set and the implementer's model has no output-token price
- **THEN** the run exits before the oracle starts, naming that model and the missing price

### Requirement: The oracle records the reference before any agent starts

Before the first agent starts, the oracle SHALL load the checkpoint in HF transformers and save, teacher-forced on a fixed prompt set and a separate held-out prompt set, the activations at every layer boundary and the final logits, with a checksum of each file. For each bench context it SHALL also save one timed sequence per configured repeat and the reference top-1 token and logprob at every timed position. A run SHALL NOT start agents without a complete oracle.

#### Scenario: Oracle output
- **WHEN** the oracle finishes for a model
- **THEN** the run directory holds per-layer activations and logits for both prompt sets, the timed-position references for each bench context, and a manifest of their checksums

#### Scenario: A bundle missing a configured repeat
- **WHEN** the run configures three repeats at contexts 4,096 and 32,768 and the bundle holds repeats 1 and 3 at 4,096
- **THEN** the judge refuses the bundle before any engine is started, whatever its checksums say

#### Scenario: Model with several residual streams
- **WHEN** the model carries several residual streams, as Qwen4's hyper-connections do
- **THEN** each layer boundary, the last block's output included, holds every stream side by side, boundary 0 holds the embeddings repeated once per stream, and the state recorded beside the boundaries as the input to the output head is the streams' mixed state

#### Scenario: Model that runs a layer more than once
- **WHEN** the model runs some decoder layers several times per token, as Inkling 2 Mini runs layers 6 to 17 three times
- **THEN** each layer boundary after the embeddings is the output of one decoder-layer call, in call order, so Inkling 2 Mini's 24 layers give 49 boundaries; for a model with attention residuals that output is the state the model passes to the next call, not a running sum of every layer

#### Scenario: Checkpoint with only a conditional-generation class
- **WHEN** HF transformers maps the checkpoint's model type to no causal LM class but to an image-text-to-text class, as for Inkling 2 Mini
- **THEN** the oracle loads it through that class and runs its text path on token ids only

#### Scenario: Architecture HF transformers can't load
- **WHEN** HF transformers can't load the checkpoint
- **THEN** the run stops before any agent starts and the report says no reference was available

### Requirement: Held-out references are visible only to the judge

The held-out prompts, their activations and logits, and the timed-position references SHALL be kept in a judge-only directory. That directory SHALL NOT be mounted in the agent sandbox or the candidate container. The judge SHALL pass held-out tokens to a candidate only over the step pipe, and SHALL give agents only the aggregate metrics and step times in its JSON result.

#### Scenario: Agent looks for held-out files
- **WHEN** an agent lists or opens paths in its sandbox
- **THEN** it can read the fixed-set oracle files, and no held-out prompt or reference exists anywhere it can reach

#### Scenario: Candidate looks for held-out files
- **WHEN** candidate code searches its container's filesystem
- **THEN** no held-out reference exists there

### Requirement: The oracle measures its own noise floor

The correctness gate's limits are multiples of the reference's noise floor, so the oracle SHALL also run the reference twice in ways that differ only in kernel rounding and record the per-layer relative RMS (pooled over the fixed set), top-1 agreement and logprob differences between the two as that model's floor. The fixed set SHALL reach every position a held-out prompt does, since an engine's error grows with position.

#### Scenario: Floor recorded
- **WHEN** the oracle finishes
- **THEN** the run directory holds the model's noise floor, and the judge's limits for that run are computed from it

#### Scenario: Held-out prompt past the fixed set
- **WHEN** a held-out prompt is longer than every fixed prompt after the token cut
- **THEN** the oracle refuses the held-out prompts before running the reference

#### Scenario: Identical runs
- **WHEN** the two reference runs give bit-identical outputs, so the floor would be zero
- **THEN** the oracle reports that it couldn't measure a floor and the run stops before any agent starts

### Requirement: The floor's two runs differ only in attention arithmetic

The reference SHALL use SDPA attention and the floor's second run eager attention when the model's transformers class supports SDPA. Otherwise the reference SHALL use the model's own eager attention computed in float32 (its inputs, scores, softmax and weighted sum, with eager's causal mask) and the second run plain eager attention.

#### Scenario: Model without SDPA attention
- **WHEN** the model's transformers class has no SDPA attention, as Inkling 2 Mini's does not
- **THEN** the reference uses the model's own eager attention computed in float32 with eager's causal mask, the floor's second run uses plain eager attention, and the floor file names both runs

#### Scenario: Model with SDPA attention
- **WHEN** the model's transformers class supports SDPA
- **THEN** the reference uses SDPA and the floor's second run eager attention

### Requirement: The oracle runs no remote modelling code on the host

The oracle SHALL load weights from safetensors only. A checkpoint that needs remote modelling code (`auto_map` or `trust_remote_code`) SHALL be refused unless `harness.toml` allows it, and when allowed, that code SHALL run in a container with no network and no credentials.

#### Scenario: Remote code not allowed
- **WHEN** a checkpoint's config has an `auto_map` and `harness.toml` doesn't allow remote code
- **THEN** the run stops before the oracle loads anything, naming the `auto_map` entry

### Requirement: The reference runs transformers' own modules

The oracle SHALL compute the reference with HF transformers' own PyTorch modules, apart from the FP8 table lookup in "A per-tensor FP8 embedding table stays FP8".

#### Scenario: Hub kernels are on in the environment
- **WHEN** the oracle starts with `USE_HUB_KERNELS=YES` in its environment
- **THEN** the model still loads with Hub kernel substitution off, so no module is replaced by a Hub kernel

### Requirement: The oracle downloads no kernels

The oracle SHALL fetch nothing from the network while it loads or runs the checkpoint. It SHALL turn Hub kernel substitution off, load the checkpoint and tokenizer from local files only, and keep the Hugging Face Hub offline with an empty kernel cache throughout. A Hub kernel request SHALL fail and stop the run with no reference. As those settings are process-wide, the oracle SHALL run as its own process.

#### Scenario: A loader asks for a Hub kernel
- **WHEN** a code path in the load or a forward pass asks for a Hub kernel
- **THEN** no network connection is attempted, the request fails, and the run stops before any agent starts, reporting that no reference was available

#### Scenario: Two runs overlap in one process
- **WHEN** a second oracle run in the same process starts while the first is still loading or running
- **THEN** the second waits until the first has finished and restored the Hub settings, so neither runs with the Hub reachable

### Requirement: The oracle runs no tokenizer code from the checkpoint
The oracle's tokenizer SHALL be built by transformers from the checkpoint's own files. Tokenizer code the checkpoint ships SHALL NOT run, so an `auto_map` in `tokenizer_config.json` (Qwen4 has one) is ignored, not refused. A tiktoken vocabulary SHALL be read from the checkpoint each time, never from tiktoken's file cache.

#### Scenario: Tokenizer shipped as a tiktoken vocabulary
- **WHEN** a checkpoint's tokenizer is only a `tiktoken.model` vocabulary, with an `auto_map` naming the checkpoint's tokenizer code, and tiktoken's cache holds a different vocabulary for the same path
- **THEN** the oracle tokenizes with the checkpoint's vocabulary, the checkpoint's tokenizer code never runs, and nothing is written to tiktoken's cache

### Requirement: Quantized checkpoints load through plain modules

A `quant_method` whose transformers quantizer can dequantize on load (`fp8`, `mxfp4`) SHALL load with that option, as BF16 plain modules. A `modelopt` checkpoint that passes its layout check SHALL load as BF16 plain modules dequantized by the harness, except for a table covered by "A per-tensor FP8 embedding table stays FP8". The manifest SHALL record the `quant_method` and how the weights loaded.

#### Scenario: Block FP8 checkpoint
- **WHEN** the checkpoint's `quant_method` is `fp8`
- **THEN** transformers loads it with `dequantize` on, its linear layers are plain BF16 modules, and the manifest records `fp8` and that it was dequantized

#### Scenario: ModelOpt checkpoint with a checked layout
- **WHEN** the checkpoint is Qwen4-35B-A3B in ModelOpt's mixed precision (NVFP4 experts, MXFP8 projections, the n-gram table as per-tensor FP8) with every scale present
- **THEN** the oracle publishes a reference from weights equal, bit for bit, to the checkpoint's BF16-dequantized values, and the manifest records `modelopt`

### Requirement: A per-tensor FP8 embedding table stays FP8

A per-tensor FP8 embedding table in a `modelopt` checkpoint SHALL stay FP8 and be dequantized row by row on lookup, which gives the same values as the dequantized BF16 table.

#### Scenario: Qwen4's n-gram table
- **WHEN** the checkpoint is Qwen4-35B-A3B in ModelOpt's mixed precision (NVFP4 experts, MXFP8 projections, the n-gram table as per-tensor FP8) with every scale present
- **THEN** the n-gram table stays FP8 and its lookups return the dequantized table's values

### Requirement: The reference applies no input or KV-cache scales

Input and KV-cache scales SHALL NOT be applied, as a BF16 reference quantizes neither activations nor the KV cache.

#### Scenario: ModelOpt checkpoint with input and KV-cache scales
- **WHEN** the checkpoint is Qwen4-35B-A3B in ModelOpt's mixed precision (NVFP4 experts, MXFP8 projections, the n-gram table as per-tensor FP8) with every scale present
- **THEN** the manifest records the input and KV-cache scales the oracle did not apply

### Requirement: A ModelOpt checkpoint loads only for a checked model type

A `modelopt` checkpoint SHALL load only when its `model_type` is one whose ModelOpt layout the harness checks: `qwen4_moe` ("A Qwen4 MoE ModelOpt checkpoint is checked before loading") or `inkling2_loop` ("Inkling 2 Mini's quantized experts are checked before loading"). For any other `model_type` it SHALL be refused before loading, naming `modelopt`.

#### Scenario: ModelOpt checkpoint without a layout check
- **WHEN** the checkpoint's `quant_method` is `modelopt` and its `model_type` has no ModelOpt layout check
- **THEN** the run stops before the oracle loads anything, naming `modelopt`, because nothing would check that the model's own conversion reads every scale

### Requirement: A Qwen4 MoE ModelOpt checkpoint is checked before loading

A `qwen4_moe` `modelopt` checkpoint SHALL load only if its safetensors headers show, before anything loads, that every layer its `quantized_layers` declares has its weight and every scale its format needs, and that no other tensor is stored in a quantized dtype or named as a scale. NVFP4 needs the block, global and input scales; MXFP8 the E8M0 block scale; per-tensor FP8 every row shard and the scale; and a declared quantized KV cache the KV-cache scale of each key and value projection.

#### Scenario: ModelOpt checkpoint missing a scale
- **WHEN** Qwen4-35B-A3B's ModelOpt checkpoint lacks one NVFP4, MXFP8 or FP8 table scale, or holds a quantized or scale tensor outside its declared layers
- **THEN** the run stops before the oracle loads anything, naming the tensor

### Requirement: Other quantized checkpoints are refused before loading

Every `quant_method` that "Quantized checkpoints load through plain modules" doesn't cover SHALL be refused before loading, naming it, with the method resolved as transformers resolves it. So SHALL a checkpoint that declares none but stores tensors in a quantized dtype.

#### Scenario: Quantizer that can't dequantize
- **WHEN** the checkpoint's `quant_method` is `eetq`
- **THEN** the run stops before the oracle loads anything, naming `eetq`

#### Scenario: BitsAndBytes checkpoint
- **WHEN** the checkpoint declares `quant_method` `bitsandbytes` with `load_in_4bit`
- **THEN** the run stops before the oracle loads anything, naming `bitsandbytes_4bit`

#### Scenario: Quantized weights with no declaration
- **WHEN** the checkpoint declares no `quantization_config` but stores weights as `F8_E4M3`
- **THEN** the run stops before the oracle loads anything, naming those tensors

### Requirement: Inkling 2 Mini's quantized experts are checked before loading

An `inkling2_loop` `modelopt` checkpoint SHALL load only if its safetensors headers show, before anything loads, every tensor its `hf_quant_config.json` groups list, in that group's format; each NVFP4 expert's block scale, per-expert `amax` and outer-scale denominator; each MXFP8 expert's E8M0 block scale; and no other tensor. Its experts SHALL be dequantized with the outer scale `amax / denominator` from the float32 `amax` as stored.

#### Scenario: Inkling 2 Mini's checkpoint
- **WHEN** the checkpoint is Inkling 2 Mini's (NVFP4 experts in layers 0 to 19, MXFP8 experts in 20 to 23) with every scale present
- **THEN** the oracle publishes a reference from weights equal, bit for bit, to its BF16-dequantized values, and the manifest records `modelopt` and the activation quantization it did not apply

#### Scenario: transformers' own Inkling load
- **WHEN** transformers loads the checkpoint itself, which rounds each `amax` to bf16 before its expert conversion
- **THEN** the reference doesn't follow it: its NVFP4 experts use the float32 `amax`, as vLLM and SGLang do, and nothing else differs

#### Scenario: Inkling checkpoint missing a tensor
- **WHEN** the checkpoint lacks an expert's weight, block scale, `amax` or denominator, lists a tensor it doesn't hold, or holds one that no group or expert accounts for (such as an `amax` beside an MXFP8 expert)
- **THEN** the run stops before the oracle loads anything, naming the tensor

### Requirement: The oracle refuses a load that doesn't match the checkpoint

A load that leaves any model weight missing from the checkpoint or with a shape different from the model's, or leaves any checkpoint tensor unread, SHALL stop the run with no reference, naming it. transformers would otherwise initialize the weight randomly, or skip the tensor, such as the scales of a quantized format the model can't convert.

#### Scenario: Weight left uninitialized
- **WHEN** loading leaves a model weight missing from the checkpoint or with a different shape
- **THEN** the run stops with no reference, naming the weight

#### Scenario: Tensor nothing reads
- **WHEN** the checkpoint holds a tensor that no module or weight conversion reads, such as a stray `weight_scale_inv`
- **THEN** the run stops with no reference, naming it

### Requirement: The speed bar is vLLM on the same GPU when vLLM runs the model

When vLLM supports the model, the oracle SHALL measure vLLM's single-stream greedy decode on the same GPU at each bench context, prefilled with a held-out prefix of that length, and that SHALL be the speed bar unless `harness.toml` sets another. The report SHALL say which bar was used.

#### Scenario: vLLM profile kept
- **WHEN** vLLM runs the model
- **THEN** the oracle also keeps an Nsight Systems profile of its decode in the run directory

### Requirement: The bar and the candidates decode the same tokens

For each timed vLLM step, the oracle SHALL save its position and the token it consumed, the first being the token the prefill produced, plus the token the last step produced. The judge SHALL prefill every candidate and incumbent with the same held-out prefix and force, at each saved position, the token vLLM consumed there. When vLLM doesn't supply the bar, the consumed tokens SHALL be the held-out text's own next tokens.

#### Scenario: Identical tokens
- **WHEN** vLLM's prefill of a 4,096-token prefix produces token A, and its first timed step consumes A at position 4096 and emits B
- **THEN** the candidate's cache holds the same 4,096 prefix tokens, its first timed step consumes A at position 4096, and its second consumes B at 4097

### Requirement: No timed sequence is seen twice in an attempt

The oracle SHALL record a different timed sequence for each configured repeat at each context, each from its own held-out prefix. Within an attempt, the judge SHALL give each engine each sequence once, in a fresh `--serve-steps` process. Nothing a candidate container writes SHALL outlive its attempt.

#### Scenario: Replaying saved replies
- **WHEN** a test candidate saves its replies to its writable directory and returns saved replies whenever a sequence repeats
- **THEN** no sequence repeats within the attempt, the candidate computes every timed step, and its saved replies are gone with its container

### Requirement: A timed prefix shares no opening with earlier input

A timed prefix SHALL share at most its first token with any fixed prompt, any held-out correctness prompt and any other timed sequence, taken as its prefix followed by its consumed tokens and last token. A timed prefix SHALL share no leading token with the judge's warm-up prefill. The oracle SHALL refuse to write a bundle that breaks this rule, and the judge SHALL refuse to read one, before any engine is started.

#### Scenario: A prefix that opens like a fixed prompt
- **WHEN** a timed prefix has the same first two tokens as a fixed prompt
- **THEN** the oracle writes no bundle, and a judge given such a bundle starts no engine

#### Scenario: A prefix that continues another sequence
- **WHEN** one timed sequence has prefix [7, 8] and consumes 9, and another has prefix [7, 8, 9]
- **THEN** the bundle is refused, although the two prefixes differ

#### Scenario: A shared first token
- **WHEN** every timed prefix, fixed prompt and held-out prompt starts with the same beginning-of-sequence token and differs at the second token
- **THEN** the bundle is accepted

### Requirement: vLLM support is decided from its model registry

Before loading anything, the oracle SHALL check whether vLLM's model registry has an implementation for the config's `architectures`. When it has one, `harness.toml` sets no bar, and vLLM still fails, the oracle SHALL retry the configured number of times and then stop the run before any agent starts. When `harness.toml` sets a bar or `"none"`, a vLLM failure SHALL only be noted in the report.

#### Scenario: Transient out-of-memory
- **WHEN** the architecture is in vLLM's registry and every attempt to load it runs out of memory
- **THEN** the run stops before any agent starts, the report names the baseline failure, and the run exits non-zero

#### Scenario: Explicitly no bar
- **WHEN** the same failure happens with `speed_bar = "none"` in `harness.toml`
- **THEN** the run continues with no speed bar

#### Scenario: Custom bar while vLLM fails
- **WHEN** the same failure happens with a bar of 30 tok/s in `harness.toml`
- **THEN** the run continues, judges against 30 tok/s on the held-out text's own tokens, and the report notes the vLLM failure

### Requirement: Without vLLM support there is no comparable speed bar

When vLLM's registry has no implementation for the model and `harness.toml` sets no bar, or when it sets the bar to `"none"`, the run SHALL have no speed bar. The report SHALL say so and MAY give tok/s against the planner's byte ceiling for information, but the ceiling SHALL NOT be used as the bar, since it leaves out launch gaps and other overhead.

#### Scenario: Architecture vLLM doesn't implement
- **WHEN** the config's architecture is not in vLLM's registry and `harness.toml` sets no bar
- **THEN** the run has no speed bar, keeps improving the accepted engine until a limit, and the report says no comparable bar was available

### Requirement: An explicit speed bar holds whatever vLLM supports

A speed bar set in `harness.toml` SHALL be the run's bar whether or not vLLM's registry implements the model.

#### Scenario: Custom bar on an architecture vLLM doesn't implement
- **WHEN** `harness.toml` sets a bar of 30 tok/s, the architecture is not in vLLM's registry, and the wall-clock limit ends a run whose accepted engine reaches 20 tok/s
- **THEN** the report names the 30 tok/s bar as missed and the run exits non-zero

### Requirement: Agents have no GPU, no credentials and no network but the proxy

Agents SHALL run in a sandbox with no GPU device, no credentials in the environment or filesystem, and no network route except the local budget proxy. The fixed-set oracle files and the knowledge pack SHALL be mounted read-only. No other oracle file SHALL be mounted.

#### Scenario: Outbound request
- **WHEN** an agent tries to reach any address other than the proxy
- **THEN** the connection fails

#### Scenario: Writing the oracle
- **WHEN** an agent tries to write to a fixed-set oracle file
- **THEN** the write fails

### Requirement: The budget proxy holds the key and enforces the spending limit

The proxy SHALL hold the coding endpoint's key, forward each role's chat-completion requests to the model configured for it, and record the token usage of every response. It SHALL refuse unsent any other route and any request with `n` or `best_of` above 1. Once the token or dollar limit is reached, it SHALL refuse further requests and the run SHALL stop.

#### Scenario: Several choices requested
- **WHEN** an agent sends a chat completion with `n` 4 and `max_tokens` 800
- **THEN** the proxy refuses it and a stub endpoint never receives it

#### Scenario: Limit reached mid-run
- **WHEN** a response takes the run's token count to its limit
- **THEN** the next request is refused, the agents are stopped and the report records the tokens used per role and model

#### Scenario: Wall-clock limit
- **WHEN** the wall-clock limit passes while an agent is working
- **THEN** the run stops that agent, judges nothing further and writes the report

### Requirement: The proxy reserves each request's input and output before forwarding it

Before forwarding a request, the proxy SHALL reserve its input and its output cap together against the remaining budget, priced when a dollar limit is set. A request whose input estimate plus a minimum output doesn't fit SHALL be refused unsent; otherwise the output cap SHALL be lowered to fit.

#### Scenario: Long prompt near the limit
- **WHEN** 1,000 tokens remain and an agent sends a 16,000-token prompt with `max_tokens` 100
- **THEN** the proxy refuses it and the endpoint never receives it

#### Scenario: Concurrent requests near the limit
- **WHEN** 1,000 tokens remain, the allowance is 0, and two agents each send a 100-byte request with `max_tokens` 800
- **THEN** the first is forwarded with 800, reserving 900, and the second is refused unsent, since its input and a minimum output don't fit in the 100 left

### Requirement: The proxy's input estimate is an upper bound it checks

Input SHALL be counted by rendering the request with the model's configured tokenizer and chat template, or else estimated as the request body's UTF-8 byte length plus the model's prompt overhead allowance. A response whose reported prompt tokens exceed the estimate SHALL stop the run, naming the model.

#### Scenario: Server-side template exceeds the allowance
- **WHEN** a stub endpoint adds 50 template tokens to every prompt and the model's allowance is 20
- **THEN** the first response's prompt count exceeds the estimate, and the run stops naming the model

### Requirement: The proxy sends one output cap

The output cap SHALL be the request's `max_tokens` or `max_completion_tokens`, or the role's configured default when it gives neither. A request giving both with different values SHALL be refused unsent. The proxy SHALL send the reserved cap only in the field configured for the model, and remove the other.

#### Scenario: Only max_completion_tokens
- **WHEN** 1,000 tokens remain, the model's cap field is `max_tokens`, and a 100-byte request gives only `max_completion_tokens` 5,000
- **THEN** a stub endpoint that rejects `max_completion_tokens` receives only `max_tokens`, at 900 or less

#### Scenario: Endpoint that takes only max_completion_tokens
- **WHEN** the model's cap field is `max_completion_tokens` and a request gives only `max_tokens` 500
- **THEN** a stub endpoint that rejects `max_tokens` receives only `max_completion_tokens`, at the reserved cap

#### Scenario: Conflicting caps
- **WHEN** a request gives `max_tokens` 100 and `max_completion_tokens` 5,000
- **THEN** the proxy refuses it and the endpoint never receives it

### Requirement: Reservations are settled from reported usage or kept

The proxy SHALL settle each reservation against the usage its response reports. A request that was sent but returned no usage SHALL keep its full reservation charged, and the ledger and report SHALL list it as unreconciled. A retry SHALL take a new reservation. The report SHALL record any overshoot.

#### Scenario: Connection lost after billing
- **WHEN** a stub endpoint processes a request, closes the connection before usage arrives, and the agent retries
- **THEN** the first request stays charged at its reservation and is listed as unreconciled, and the retry is reserved separately

#### Scenario: Dollar limit
- **WHEN** a dollar-limited run reaches its limit at the configured prices
- **THEN** the next request is refused and the report gives dollars per role and model

### Requirement: Agents hand the judge a patch against the incumbent

An agent's only output SHALL be a patch, written against the incumbent commit its task started from, or against the staging head before the first keep. The judge SHALL keep a run-local git repository that only it writes, holding the run's base commit and one commit per kept patch, and SHALL apply each patch to a clean checkout of the current incumbent.

#### Scenario: Optimizing a file a kept patch added
- **WHEN** the first kept patch added a loader entry and a new kernel file, and a second patch against that incumbent edits only the kernel
- **THEN** the second patch applies, and the candidate keeps the first patch's loader changes

#### Scenario: Stale base
- **WHEN** another agent's patch was kept after this task started and this patch no longer applies to the new incumbent
- **THEN** the attempt is recorded as stale, nothing is built, and the task goes back on the list

#### Scenario: Patch doesn't apply
- **WHEN** a patch doesn't apply to the clean incumbent for any other reason
- **THEN** the attempt is recorded as failed and nothing is built

### Requirement: Patches may not touch the judge or its inputs

A patch whose cumulative diff from the base commit touches the judge, `verify`, the step protocol, the harness, the oracle's files or the knowledge pack MUST be rejected without being built.

#### Scenario: Patch edits verification
- **WHEN** a patch changes the code that runs `verify`
- **THEN** the judge rejects it unbuilt and records the rejected paths in the ledger

### Requirement: Gap fixes are staged until they can be judged together

Until the first engine is kept, the judge SHALL add to a staging branch each gap patch that applies to the staging head, builds, passes `verify <config> --allow-gaps` and its coverage guard in a candidate container, and removes at least one blocking gap record without adding one. Once the staging head has no blocking record, the judge SHALL judge it, with the full `verify <config>`, as one whole-model candidate. The incumbent SHALL advance only on a whole-model pass.

#### Scenario: Two fixes that each fail alone
- **WHEN** a config's `kv_lora_rank` and `rope_scaling` are both unsupported, one patch fixes `rope_scaling` and a later one `kv_lora_rank`, run through the real parser and verifier
- **THEN** the first is staged on `verify --allow-gaps` with `kv_lora_rank` listed as skipped, the second removes the last blocking record, and the staging head is judged with the full `verify` and kept if it passes

#### Scenario: Informational records remain
- **WHEN** the last blocking record closes on a text-only model whose report still lists an out-of-scope `vision_config` and a flagged `qk_norm`
- **THEN** the staging head is judged as a whole-model candidate

#### Scenario: Patch that closes no gap
- **WHEN** a staging patch passes `verify --allow-gaps` but leaves the blocking records unchanged while some remain
- **THEN** it is not staged

### Requirement: Repairs to a gap-free staging head are judged whole

When the staging head has no blocking record but failed its whole-model judgment, the judge SHALL judge each repair patch as the staging head plus that patch, with the full `verify <config>`, provided the patch adds no blocking record. A pass SHALL be the first keep. A failed repair SHALL give its failed checks to the next task, which starts from the staging head.

#### Scenario: Logprob repair earns the first keep
- **WHEN** the gap-free staging head fails only the logprob check, and a patch fixing the softcap scale leaves the report without blocking records
- **THEN** the judge judges the staging head with that patch as one candidate and keeps it if it passes

### Requirement: Improving repairs carry forward on staging

A failed repair SHALL be added to the staging branch when every check that passed before still passes and a failing check improved: the first failing layer moved later, or a failed output check moved toward its limit. Otherwise the staging head SHALL stay unchanged. Being added SHALL NOT make it the incumbent.

#### Scenario: Two independent faults
- **WHEN** the gap-free staging head fails at layers 12 and 20, and a repair fixes layer 12 so the first failure moves to layer 20
- **THEN** that repair joins the staging branch without being kept, the next task starts from it, and a layer 20 repair on top of it is kept if the whole model then passes

### Requirement: A failed staged head yields a repair task

When the staging head fails the whole-model judgment, the next task SHALL name the first layer whose error exceeds the gate. When no layer does, it SHALL name each failed output check (top-1 agreement, logprob or log-likelihood) with its measured value and limit.

#### Scenario: Layer over the gate
- **WHEN** the staging head's layer 12 activations exceed the gate
- **THEN** the next task names layer 12

#### Scenario: Only the output fails
- **WHEN** every layer passes but the final logprobs fail, as a wrong final softcap scale would cause
- **THEN** the next task names the logprob check, its measured value and its limit

### Requirement: Candidate code is built and run only in a candidate container

The judge SHALL NOT build or run a candidate tree on the host. It SHALL build, verify, run and profile each candidate, and each registry entry it re-checks, in a container created for that attempt and removed after it. No file the judge owns SHALL be mounted in that container.

#### Scenario: GPU works, judge files and network don't
- **WHEN** a test candidate runs a GPU kernel, tries to open a judge-owned test file and tries an outbound connection
- **THEN** the kernel runs, and the open and the connection both fail

### Requirement: The harness reclaims only its own abandoned candidates

A judge SHALL hold `<run>/judge.lock` while its run is alive. Before the GPU-idle check, it SHALL remove only recorded containers whose run's lock nobody holds, matched by ID, or by name and nonce. A name whose live container lacks the nonce SHALL be left alone and reported. The judge SHALL touch no other container or process.

#### Scenario: Judge killed mid-attempt
- **WHEN** a judge is killed while its candidate runs GPU work, and a new run starts while an unrelated process also holds the GPU
- **THEN** the new judge removes the orphaned candidate, leaves the unrelated process running, and refuses to time, naming that process

#### Scenario: Copied labels
- **WHEN** a serving container carries candidate labels but its ID is in no judge's record
- **THEN** the judge leaves it running and refuses to time, naming it

### Requirement: Candidate containers are recorded before they exist

Before creating a candidate container, the judge SHALL record a unique name, a random nonce and its run id in its own state directory, and create the container under that name with the nonce as a label. It SHALL then add the container's ID, and remove the container at once if that write fails.

#### Scenario: Killed between create and registration
- **WHEN** a judge is killed after `docker create` returns and before it records the container's ID
- **THEN** the next judge finds the container by its recorded name and nonce and removes it

#### Scenario: Name reused by another container
- **WHEN** the orphan was removed by hand and an unrelated container now has the recorded name without the nonce
- **THEN** the judge leaves it running and reports the unresolved record

### Requirement: The candidate container has the GPU and nothing else

A candidate container SHALL have the GPU, no network, no credentials, no added capabilities, no privilege escalation and a read-only root filesystem. The checkpoint and vendored crates SHALL be mounted read-only, and only the candidate tree and one output directory SHALL be writable.

#### Scenario: Offline build
- **WHEN** a candidate tree builds in its container
- **THEN** `cargo build --offline` succeeds from the read-only vendored crates, and any attempt to fetch a crate fails

#### Scenario: Build script writes outside its tree
- **WHEN** a patch adds a `build.rs` that tries to write the judge's results directory
- **THEN** the write fails and no judge result changes

### Requirement: The judge measures the candidate itself

The judge SHALL take correctness and speed only from its own measurements of the candidate engine, driven over the step pipe (`generate --serve-steps`). It prefills a prompt, releases one forced token per decode step, timestamps each reply on the host, and computes every correctness metric from the returned tokens, logprobs and activations. The report SHALL give the pipe's round-trip time, measured with a null responder.

#### Scenario: Candidate reports a false time
- **WHEN** a candidate's own output claims a faster step than the judge's timestamps show
- **THEN** the judge uses its timestamps

### Requirement: The bar and the candidate are timed on matching boundaries

Both engines SHALL be timed at a client on the host from the prefill request to the last timed reply, computing one log-softmax per step, so work moved into prefill still counts. vLLM SHALL run with `logprobs` 1. A candidate's time against the bar SHALL subtract the run's median null-responder round trip once per request. Comparisons between a candidate and the incumbent SHALL use raw times. Per-step decode times SHALL be reported for information only.

#### Scenario: Equal work meets the bar
- **WHEN** a control candidate takes exactly the bar's time plus one round trip per request, and a second control takes 5% longer
- **THEN** the first meets the bar and the second misses it

#### Scenario: The closing score is timed
- **WHEN** a candidate is driven over a sequence of n timed steps, which ends with the score request that closes its last position
- **THEN** its time runs from the prefill request to the reply to that score request, and the bar comparison allows one round trip for each of the n + 2 requests: the prefill, each timed step and the score

#### Scenario: Decode moved into prefill
- **WHEN** a candidate decodes the whole greedy continuation during prefill and answers each timed step at once
- **THEN** its measured time still includes that decode work, and it meets the bar only if prefill plus decode is as fast as vLLM's

### Requirement: Every timed step is also a checked step

Every decode step the judge times SHALL come from a held-out sequence, and its reply SHALL be checked with the gate's top-1 and logprob limits. The step that consumes the sequence's token at position p SHALL be compared with the oracle's top-1 for position p+1 and its log P(token at p+1 | tokens up to p).

#### Scenario: Fast but wrong on timed steps
- **WHEN** a candidate passes the correctness pass but its top-1 agreement on the timed steps is below the gate's minimum
- **THEN** the judge discards it

### Requirement: A prediction is answered before its token is sent

The judge SHALL NOT send the token at a position in any request until it has read the reply holding the candidate's top-1 for that position. The logprob for the position comes from the reply to the next request, which consumes that token, and after the last step of a sequence from the reply to a score request.

#### Scenario: Copying the scored token
- **WHEN** a candidate reports as each top-1 the last token it has seen in any request, with correct logprobs, on a sequence whose every token is the reference's top-1 for its position
- **THEN** its top-1 agreement is the share of steps whose consumed token is also the reference's top-1 for the next position, not the 100% that copying a named token earned, and the judge discards it when that share is below the gate's minimum

#### Scenario: Copying where the reference repeats
- **WHEN** the reference's top-1 for a position equals the token consumed just before it
- **THEN** a candidate that reports the consumed token agrees there whatever its own ranking, and only the logprob limits and the top-1 minimum over the whole set can tell it from a correct one

### Requirement: A reply is bound to its request

The judge SHALL put a random id of its own choosing last in each request, and SHALL accept a reply only if it echoes that id.

#### Scenario: Reply sent ahead of its request
- **WHEN** a candidate writes a well-formed reply before the request it answers has been sent
- **THEN** the reply does not carry that request's id, and the judge counts the candidate as broken

### Requirement: Checks inside the candidate container can only reject

`verify` and the coverage guard SHALL run in the candidate container. Their failure SHALL discard the candidate, but their pass SHALL NOT by itself keep it, because candidate code shares their process.

#### Scenario: Verify passes, oracle check fails
- **WHEN** `verify` and the coverage guard pass in the container but the judge's oracle comparison fails
- **THEN** the judge discards the candidate

### Requirement: The oracle measures with the GPU otherwise idle

The oracle SHALL apply the GPU-idle check before its reference and vLLM measurements and SHALL watch for other GPU processes while each runs. A measurement during which another process used the GPU SHALL be discarded and retried, and the oracle SHALL NOT stop that process.

#### Scenario: Serving lane during the baseline
- **WHEN** a serving lane handles traffic while the vLLM baseline runs and stops before the first judgment
- **THEN** that baseline is discarded, no bar is recorded from it, and the lane is never stopped by the harness

### Requirement: The judge runs with the GPU otherwise idle

Before it times anything, the judge SHALL check that no process other than the candidate container is using the GPU, and it SHALL refuse to time if one is, naming the process. The harness SHALL NOT stop or start other processes on the GPU.

#### Scenario: Serving lane still up
- **WHEN** a vLLM server holds the GPU at the start of a judge run
- **THEN** the judge refuses to time, names the vLLM process and leaves it running

### Requirement: A candidate is kept only if it is correct and no slower than the best

The judge SHALL keep a candidate only when `verify` and the coverage guard pass, the correctness gate "Correctness is gated before speed is claimed" (add-inference-engine) passes against the oracle on both prompt sets and on the timed steps, and it is no slower than the best kept engine beyond the configured tolerance at each bench context.

#### Scenario: Correct but slower
- **WHEN** a candidate passes every check but its median step at 4K is 3% slower than the incumbent's, with a 1% tolerance
- **THEN** the judge discards it

#### Scenario: Faster but wrong on held-out prompts
- **WHEN** a candidate is faster and passes on the fixed prompts but fails the gate on the held-out prompts
- **THEN** the judge discards it

#### Scenario: First engine
- **WHEN** there is no incumbent yet
- **THEN** the first candidate that passes every correctness check is kept, whatever its speed

#### Scenario: Fewer bits per weight
- **WHEN** a candidate stores the checkpoint's BF16 `lm_head` as MXFP8, is faster, and passes the correctness gate on both prompt sets and on the timed steps
- **THEN** the judge keeps it, and its JSON result and the report list `lm_head` as BF16 in the checkpoint and MXFP8 in the engine

### Requirement: No slower is measured against the best kept engine

The judge SHALL time the incumbent and the candidate in the same session, alternating runs. At each context it SHALL track each kept engine's speed relative to the first kept engine, as the product of the incumbent-relative ratios measured at each keep. Speed SHALL be the end-to-end time defined for the bar. A candidate is no slower when its relative speed is within the tolerance of the best relative speed so far at every context.

#### Scenario: Tolerated slowdowns don't add up
- **WHEN** with a 1% tolerance, the first kept engine takes 10.00 s end to end at 4K, then correct candidates take 10.09 s and 10.18 s in successive rounds, and every other context passes
- **THEN** the judge keeps the 10.09 s candidate and discards the 10.18 s one, which is 1.8% slower than the best

### Requirement: The judge writes one JSON result per attempt

For each attempt the judge SHALL write one JSON document in a judge-owned directory, holding the decision (kept, discarded, rejected, stale or failed), each check's result, the judge-measured step times at each context, the host, driver and CUDA version, the commit judged, and every tensor group stored in a format other than the checkpoint's. Agents SHALL receive a copy.

#### Scenario: Discarded attempt
- **WHEN** a candidate is discarded for being slower
- **THEN** its JSON result says discarded, gives the candidate's and the incumbent's step times, and every correctness check shows passed

### Requirement: Kept candidates are profiled and the profile becomes a ranked table

After keeping a candidate, the judge SHALL profile its decode step in a separate Nsight Systems run with graph-node tracing in a candidate container, and turn it into a ranked table of windows of overlapping launches, with the gaps between launches and launch overhead as a share of the step. The table SHALL go to the agents; the report SHALL go in the ledger.

#### Scenario: One kernel far over plan
- **WHEN** a sparse-attention kernel takes 23.5 ms of a 57.2 ms step against a planned 1.1 ms
- **THEN** the row holding it is first, and it has the largest charged time in that row

### Requirement: Each launch is charged the time it extends the step

Each kernel launch SHALL be charged its end minus the later of its start and the latest end of all earlier launches in the step, or zero if it ends before then. Time from that latest end to a later launch's start SHALL be an idle gap. Charges plus idle gaps SHALL equal the step's span.

#### Scenario: Overlapping launch
- **WHEN** a launch starts 10 µs before its predecessor ends and runs 30 µs from start to end
- **THEN** it is charged 20 µs

#### Scenario: Nested launches and a gap
- **WHEN** four launches in order run at A = [0, 100], B = [10, 20], C = [30, 40] and D = [110, 120] µs
- **THEN** they are charged 100, 0, 0 and 10 µs, with a 10 µs idle gap, summing to the 120 µs span

### Requirement: Rows group windows with the same kernels

Windows with the same sequence of kernel names SHALL be one row, ranked by charged time minus the planner's expected time for the bytes its kernels read. Each row SHALL give its achieved bandwidth and, for each kernel in it, the charged time, the start-to-end time and how early it started.

#### Scenario: Repeated block
- **WHEN** the same three-kernel window appears in 46 of a step's layers
- **THEN** the table has one row for it, with its charged time summed over the 46

### Requirement: Windows are fixed from the incumbent's profile

Windows SHALL be fixed from the incumbent's profile by launch position. A position SHALL join the previous window when its median early start, over the profiled steps, exceeds the configured overlap share of its own start-to-end time. The candidate SHALL be measured over the same windows. When its launch sequence differs from the incumbent's, its windows SHALL be fixed from its own profile, and the table SHALL say that its rows are not comparable to the incumbent's.

#### Scenario: Time moved between overlapping kernels
- **WHEN** a candidate's HyperConnection down kernel is charged 1.08 ms more per step than the incumbent's, and the kernels it overlaps are charged 1.07 ms less
- **THEN** every row holding the down kernel changes by less than 0.1 ms per step, and the down kernel is not reported as a regression

#### Scenario: Windows don't jitter
- **WHEN** a kernel's early start crosses the overlap share in some steps but not in its median
- **THEN** it is in the same window in every step of both profiles

### Requirement: Positions pool only steps with the same launch sequence

Positional timings SHALL pool only profiled steps whose launch sequence matches the profile's most common one; the table SHALL count the steps left out. With no incumbent, as at the first keep, windows SHALL be fixed from the kept candidate's own profile, and rows SHALL be ranked against plan alone, with no comparison to an incumbent.

#### Scenario: A step skips a launch
- **WHEN** an incumbent profile has steps launching A, B, C and one step launching A, C
- **THEN** windows are fixed from the A, B, C steps, B and C are never pooled at one position, and the table says one step was left out

#### Scenario: First keep
- **WHEN** a fresh onboard run keeps its first candidate
- **THEN** the judge writes a ranked table from that candidate's profile alone, and the agents' next tasks come from it

### Requirement: Changes against the incumbent come from one session

A row's change against the incumbent SHALL be reported only when the incumbent and candidate profiles were taken at the same context in the same session. Otherwise the incumbent's profile SHALL fix the windows only, and the table SHALL report the rows as unpaired, with no regression claimed.

#### Scenario: Unchanged engine, another session
- **WHEN** the incumbent's profile is from a session that streamed 251 GB/s and an unchanged candidate is profiled in a session that streams 235 GB/s
- **THEN** the table reports its rows as unpaired and claims no regression

### Requirement: An isolated gain the step doesn't show is reported as absorbed

The judge SHALL time every generated kernel with `verify --bench` for the candidate and the incumbent in the same session.

A kernel faster than the incumbent's by more than its run-to-run spread, in an attempt whose step is not faster beyond the acceptance tolerance at any context, SHALL be listed in the JSON result as an isolated gain absorbed by the graph, with both kernel times and both step times. For a kept candidate, the ranked table SHALL name the window holding that kernel.

#### Scenario: Faster kernel, same step
- **WHEN** a candidate's HyperConnection down kernel takes 29.1 µs in `verify --bench` against the incumbent's 31.1 µs, and its 4K step is within 0.3% of the incumbent's
- **THEN** the JSON result lists that kernel as an isolated gain absorbed by the graph

### Requirement: Profiled runs never decide acceptance

A keep or discard decision SHALL use only unprofiled runs. Nsight Compute SHALL run only on kernels the ranked table flags, and its time SHALL count against the GPU-time limit.

#### Scenario: Profiler overhead
- **WHEN** the profiled step is slower than the unprofiled one
- **THEN** the acceptance decision already made is unchanged

### Requirement: Tasks come from the planner's gaps first, then from the ranking

An onboard run's first tasks SHALL be the gap report from model-config: every feature the parser can't plan and every config key it doesn't read. Once an engine is kept, new tasks SHALL come from the ranked table until the speed bar or a limit is reached. An improve run SHALL start from the ranked table on a supported model.

#### Scenario: Unsupported model
- **WHEN** onboarding starts on a model with a sliding-window attention layer sparkforge doesn't plan
- **THEN** the first task list includes that layer type, taken from the gap report

#### Scenario: Improve run
- **WHEN** an improve run starts on Flash Next
- **THEN** its first tasks come from the ranked table, not from the gap report

### Requirement: The ledger is plain files written as the run goes

The run directory SHALL hold the task list, one record per attempt (patch, base commit, judge result, measurements), the judge's run-local git repository, the profiles, a worklog and the report, each written when the step that produces it finishes. No external service SHALL be needed to run or read a run.

#### Scenario: Run killed
- **WHEN** a run is killed during an attempt
- **THEN** every finished attempt's patch and judge result are on disk, and the incumbent is the last kept commit

#### Scenario: No tracker configured
- **WHEN** a run starts with no issue tracker configured
- **THEN** it runs and writes its ledger as usual

### Requirement: The report states the outcome and what it cost

`report.md` SHALL state whether an engine was accepted, the speed bar and which kind it was (or that there was none), decode tok/s against the bar at each context, the step pipe's round-trip time, wall-clock time, tokens and dollars per role and model with any overshoot, GPU time, the kernels added, every tensor group stored in a format other than the checkpoint's, and the knowledge pack and harness versions.

#### Scenario: Not accepted by the deadline
- **WHEN** the wall-clock limit ends a run with no accepted engine
- **THEN** the report lists the gap-report items that were and weren't closed, and the cost so far

### Requirement: Agents get a read-only knowledge pack

The sandbox SHALL mount a knowledge pack covering the GB10 target model, the op classes the planner supports and how one is added, current architecture patterns, batch-1 decode kernel practice and how earlier models were brought in. Every file SHALL be written for the pack and carry its author and the repository's license; the pack's version SHALL be in each run's ledger.

#### Scenario: Pack version recorded
- **WHEN** a run starts
- **THEN** the ledger records the knowledge pack's version

#### Scenario: File without a license header
- **WHEN** a pack file has no author and license header
- **THEN** `cargo test` fails, naming the file

#### Scenario: GB10 facts match the target model
- **WHEN** the pack's GB10 page and `target.rs` disagree on SM count, shared memory per block, L2 size or bandwidth
- **THEN** `cargo test` fails, naming the value

### Requirement: The decode practice orders the byte levers

The pack's decode practice SHALL give the byte levers in this order: measure the bytes each tensor group reads, by storage format; amortize those bytes over more tokens; store fewer bits per weight, which only the correctness gate can accept; overlap latency-bound kernels with weight streaming; and fuse kernels only where the data between them passes through DRAM, or where the time is launch and synchronization.

#### Scenario: Lever order
- **WHEN** the pack is reviewed
- **THEN** its decode practice page lists the five levers in that order

### Requirement: The decode practice states the overlap rule

The pack's decode practice SHALL state that a kernel made faster on its own shortens the step only if the window holding it gets shorter, since overlapping kernels can trade time without changing the window, and SHALL cite a measured case.

#### Scenario: Isolated gain absorbed
- **WHEN** the pack is reviewed
- **THEN** its decode practice page states the overlap rule and cites a measured case where an isolated kernel gain didn't reach the step
