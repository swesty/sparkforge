## MODIFIED Requirements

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

## ADDED Requirements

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
