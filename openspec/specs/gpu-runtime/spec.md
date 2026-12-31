# gpu-runtime Specification

## Purpose

Compiles generated source for GB10 and loads its entry points (`src/runtime.rs`), behind the
`cuda` cargo feature. `cudarc` loads `libcuda` and `libnvrtc` dynamically, so the crate builds,
and CI checks the feature, on machines with no GPU or CUDA toolkit.

## Requirements

### Requirement: The runtime refuses anything but GB10

Loading SHALL open GPU 0 and MUST fail unless its compute capability is exactly 12.1.

#### Scenario: Wrong GPU
- **WHEN** the runtime starts on a device reporting compute capability 12.0
- **THEN** loading fails with an error naming the expected and found capability

### Requirement: Source is compiled for sm_121a with NVRTC

`model.cu` SHALL be compiled by NVRTC with arch `sm_121a`, `--std=c++17`, `--use_fast_math`, and
the CUDA include directory supplied by the caller (CLI default `/usr/local/cuda/include`). The `a`
suffix is required for block-scaled FP4 MMA.

#### Scenario: Both examples load on a GB10
- **WHEN** `sparkforge load` runs on a DGX Spark (CUDA 13.0)
- **THEN** Llama 3.1 8B loads 10 kernels and Qwen3-30B-A3B loads 11

### Requirement: Only generated kernels are loaded, with large shared memory opted in

The runtime SHALL load a function only for manifest entries whose status is `generated`. For any
kernel whose dynamic shared memory exceeds 48 KB it SHALL set
`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` to that size at load time, because the launch
otherwise fails.

#### Scenario: Large activation vector
- **WHEN** a GEMV with K greater than 24576 and at most 50688 (more than 48 KB of staged activations, within the 101376 B limit) is loaded
- **THEN** its function has the dynamic shared memory attribute set to 2*K bytes

### Requirement: The feature compiles without CUDA installed

`cargo check --features cuda` SHALL succeed on a machine with no CUDA toolkit or GPU.

#### Scenario: CI
- **WHEN** the Code Factory verify workflow runs on ubuntu-latest
- **THEN** `cargo check --locked --features cuda` passes

### Requirement: Greedy decode replays one CUDA Graph per step

`sparkforge generate` SHALL decode a dense BF16 checkpoint greedily on a GB10 from a pre-tokenized prompt. The prefill gives the first output token. A step SHALL read its token and position from device memory and end by writing the greedy next token and advancing the position, so one captured CUDA Graph on a non-default stream replays every later step with no host work between tokens: N tokens take N - 1 replays.

#### Scenario: One-token prompt, one token
- **WHEN** `generate` runs with a one-token prompt and `--steps 1`
- **THEN** the prefill of that token returns one token, with no replay and a one-position cache

#### Scenario: Llama 3.1 8B
- **WHEN** `generate` runs Llama 3.1 8B on a 20-token prompt about general relativity for 32 steps
- **THEN** the output is coherent text ("the curvature of spacetime caused by the presence of mass and energy...")

#### Scenario: Graph replay
- **WHEN** a captured step and the same step as plain launches run from the same state
- **THEN** their logits are bitwise identical and both record the argmax as the next token

### Requirement: Decode is admitted for every tensor and its buffers before CUDA starts

Before any CUDA call, `generate` SHALL take admission for every tensor it copies plus the staging buffer, the KV caches for its capacity, the activations, the token state and, with `--check`, the host reference KV cache for the whole prompt. It SHALL confirm it before allocating, and allocate the reference cache, every page it spans touched, before releasing it. The KV capacity SHALL be private to the runtime, and every step checked against it.

#### Scenario: Context that does not fit
- **WHEN** spark-5's vLLM engine holds about 100 GiB, so about 16.6 GiB can be admitted
- **THEN** 1K and 4K context fit beside it (14.96 GiB of weights plus up to 0.5 GiB of KV cache), and 32K (4 GiB of KV cache) needs the engine stopped

#### Scenario: Checked long prompt
- **WHEN** Llama 3.1 8B runs an 8192-token prompt with `--check 1` while 19.1 GiB is available
- **THEN** admission asks for 17.29 GiB instead of 16.29 (the 1 GiB reference cache) and refuses before any weight is copied

### Requirement: Decode throughput is measured against the planner

`generate --bench-ctx` SHALL time graph replays at each given context length, each from a zeroed
cache and the same input token so the order of the lengths doesn't matter, and print ms per token,
tok/s and the planner's ceiling over the timed positions (the harmonic mean of each step's ceiling).

#### Scenario: Llama 3.1 8B on GB10
- **WHEN** it runs at 1K, 4K and 32K on spark-5 with the GPU otherwise idle
- **THEN** it measures 15.5, 15.0 and 12.1 tok/s against ceilings of 15.5, 15.1 and 12.2

#### Scenario: Tiny context
- **WHEN** `--bench-ctx 1` times the steps at positions 3 to 34
- **THEN** the ceiling printed is the one over those positions (15.7 tok/s for Llama 3.1 8B), not the ceiling at a context of 1

### Requirement: Prompts are prefilled in one pass per chunk

`Runtime::prefill` SHALL run a prompt in chunks of the enabled rows (the planned prompt length in `generate`) through the row-wise kernels, the prefill GEMMs and `attn_prefill`. It SHALL fill the KV cache, then run `gemv_lm_head` and `argmax_advance` for the last position, so the next graph replay decodes that token at the next position. `generate` SHALL admit the prefill activations with the rest.

#### Scenario: Graph handoff
- **WHEN** a captured graph is replayed right after a prefill, with no host input
- **THEN** it decodes the prefill's greedy token at the position after the prompt

### Requirement: Time to first token is measured

`generate` SHALL print the prompt's time to the first token. `--bench-prefill L` SHALL time the prefill of L tokens (the prompt repeated) from a zeroed cache, after a warm-up, and print the time to the first token and tok/s.

#### Scenario: Llama 3.1 8B on GB10
- **WHEN** `--bench-prefill 128,2048,8192` runs on spark-5 with the GPU otherwise idle
- **THEN** the first token takes 99.8, 490.5 and 2,122.9 ms (1,283, 4,176 and 3,859 tok/s), against about 133 s for 2048 tokens as decode steps

### Requirement: A runtime runs only kernels generated for its model

`Kernels`, `PrefillKernels` and `prefill::Gemm` SHALL be built only when the source and manifest are exactly what the plan generates and the engine compiled that source (a private digest). They SHALL record their model and CUDA context; a runtime SHALL refuse, before allocating, a bundle for another model or context, or weights its context can't use. Decode attention scratch SHALL be sized from the splits compiled into `attn_decode_split`.

#### Scenario: Same projection widths, another head layout
- **WHEN** kernels are generated and compiled for 16 heads of 256 and offered to Llama 3.1 8B (32 of 128) under its plan, with its manifest, or under their own plan, or for 32 of 128 to a 16 x 256 model
- **THEN** every combination is refused, and both models' checks complete

#### Scenario: Weights CUDA can't reach
- **WHEN** a runtime is built over weights one of whose addresses no allocation holds
- **THEN** `Runtime::new` and `Runtime::from_host` refuse it, naming the weight

### Requirement: A step that fails partway stops the runtime until the host sets it

The runtime SHALL keep its device position and token, and its whole KV prefix, in a `cursor::Cursor`. A step, prefill or `set` failing after its first device write SHALL leave it stale, refusing steps and prefills until a `set`. Positions a failed step or prefill wrote SHALL leave the whole prefix, and `set` and prefill SHALL not reach past it until a prefill rewrites them.

#### Scenario: Readback fails at the last slot
- **WHEN** a traced step at the last cache position launches `argmax_advance` and then its logits readback fails
- **THEN** a retry is refused, instead of passing the host's capacity check while the device position is at capacity

#### Scenario: A prefill chunk fails
- **WHEN** the second chunk of a prefill from position 0 fails over 96 decoded positions, and the caller sets position 96 to resume
- **THEN** `set` refuses it, a later prompt segment is refused too, and decode resumes at 96 only after the prompt is prefilled again from 0

### Requirement: Undefined token ids are shown

`tokenizer::Decoder::decode` SHALL show an id the file doesn't define as `<unknown token ID>`, and `generate` SHALL warn, listing such ids in the prompt or output.

#### Scenario: Mismatched tokenizer
- **WHEN** ids 99 and 7 are decoded with a file that defines neither
- **THEN** the text contains `<unknown token 99>` and `<unknown token 7>` where they were

### Requirement: The Flash Next decode graph captures programmatic edges

`DecodeGraph::capture` SHALL give each launch whose kernel is in `Generated.pdl` a programmatic edge from the previous kernel node. The step's first launch has no predecessor in the graph and SHALL get no edge. Capture SHALL fail unless the graph has exactly one programmatic edge per such launch after the first. `generate --no-pdl` SHALL capture plain edges only. A kernel launched without a programmatic edge SHALL behave as before, because its wait returns at once.

#### Scenario: Edge count
- **WHEN** the Flash Next decode step is captured, with and without `--no-pdl`
- **THEN** the graph has one programmatic edge per listed launch after the first, and none with `--no-pdl`

#### Scenario: Same tokens with and without PDL
- **WHEN** `generate` runs the same prompt greedily with and without `--no-pdl`
- **THEN** the output tokens are identical

#### Scenario: Plain launches
- **WHEN** `verify` launches a decode kernel outside a graph
- **THEN** its results and bitwise replay are those of the kernel without PDL

### Requirement: Generate can run the exact mixer

`generate` SHALL ingest a Flash Next prompt with the mixer version its plan holds, the one pass by default, and with the exact kernels under `--hc-exact`. Decode's kernels SHALL NOT change. The option SHALL be refused for a dense model, with `--token-by-token` and with `--serve-steps`.

#### Scenario: Token by token
- **WHEN** `generate` is given both `--hc-exact` and `--token-by-token`
- **THEN** it fails naming the two options, before any weight is loaded

### Requirement: Generate can repeat its output exactly

With `--repeatable`, runs of the same build, prompt and options on one machine SHALL give the same output ids, above temperature 0 with the same `--seed`. `generate` SHALL then add the routed experts' rows of every prompt chunk in a fixed order, with or without `--mtp` or `--drafter`. Without the option it SHALL keep the faster order, whose output can differ between runs.

#### Scenario: Same prompt twice
- **WHEN** `generate --repeatable` runs a chunked prompt twice in separate processes with the same options, greedy, sampled with one seed, or with `--mtp` or `--drafter`
- **THEN** both runs print the same output ids

### Requirement: The repeatable option is admitted and refused before the load

Admission SHALL count the memory that `--repeatable`'s fixed order needs before any weight is copied. The option SHALL be refused for a dense model, with `--token-by-token` and with `--serve-steps`.

#### Scenario: Memory of the fixed order
- **WHEN** a Flash Next prompt of 16,384 tokens is planned with `--repeatable`
- **THEN** the chunk's MoE scratch grows by 163,840 F32 rows of 2,560 values, 1,677,721,600 bytes, and admission counts them

#### Scenario: Token by token
- **WHEN** `generate` is given both `--repeatable` and `--token-by-token`
- **THEN** it fails naming the two options, before any weight is loaded
