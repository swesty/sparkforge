<img src="assets/icon.svg" width="64" height="64" alt="">

# sparkforge

A Rust inference engine for one target: **NVIDIA DGX Spark (GB10, compute capability 12.1, `sm_121a`)**.
You give it a model's `config.json`. It works out every tensor shape, picks kernel configurations for
those exact shapes under GB10's limits, and generates CUDA source with all dimensions fixed at compile time.
That source is compiled with NVRTC into a cubin that is cached under a hash of the model, plan, and arch.

```
config.json ─▶ ModelSpec ─▶ Plan ─────────────▶ Codegen ─────────▶ NVRTC (sm_121a) ─▶ cubin cache ─▶ Runtime
               (shapes)     (tiles, grids,      (constexpr N/K/     (--features cuda)    build/<hash>/
                            splits, budget)      head_dim/GQA…)
```

The goal is the fastest engine on a single Spark, which means pushing every kernel toward GB10's
bandwidth and tensor-core limits, not just edging past another engine. The first model is
**Qwen3.8 Flash Next** (NVFP4 experts, MXFP8 projections, Gated DeltaNet and sparse attention,
HyperConnection residuals).

## Where it stands

![Decode speed against vLLM](docs/decode-vs-vllm.svg)

Qwen3.8 Flash Next NVFP4, one GB10 (spark-5), batch 1, greedy, same prompts for both engines.
Full tables, sources and caveats are in **[docs/performance.md](docs/performance.md)**.

| at `28d236a`, 2027-01-02 (SHA-914) | decode | cold time to first token, 4K / 16K / 32K / 128K |
|---|---|---|
| vLLM + b12x, DFlash2 with 7 drafts, as spark-5 serves it | 60.8 tok/s on six real tasks | 1.62 / 5.43 / 10.6 / 47.8 s |
| **sparkforge, DFlash2, drafts chosen every round** | **68.9 tok/s** on the same six | **0.85 / 2.52 / 5.0 / 21.0 s** |
| vLLM + b12x, no speculation | 28.3 / 28.2 / 27.4 tok/s at 4K / 32K / 128K | 1.22 / 4.70 / 9.6 s / not measured cold |
| **sparkforge, no speculation** | **31.6 † / 31.3 † / 30.5 tok/s** | – / **2.56 s** / – / 21.0 s |

SHA-1621, merged after this series, takes the no-speculation cold 16K prompt to **2.53 s**.

† The 4K figure is two runs and the 32K figure four. All six say `cpu_shared: yes` and are cited as an agreed exception: other programs used 1.6 to 2.2 cores for one 5 s reading
while the checkpoint was being opened, more than a minute before the timed part.

- **Answers can differ from run to run, even at temperature 0.** The default prompt path trades exact repeatability for speed. Pass
  `--repeatable` to `generate` for the same output every time from the same build, machine, prompt and options (above temperature 0, also the same `--seed`). It adds
  0.64 s to a 16K prompt (2.63 to 3.27 s) and takes 1.68 GB more memory; decode speed is the same. On the real checkpoint 30 of 30 questions
  got the same answer twice with it, and 16 of 30 without (SHA-1546).
- **Decode without speculation** is 11% faster than vLLM's at 4K, 32K and 128K († above). A step reads 6,861 MB, which takes 26.1 ms at the measured
  262.6 GB/s streaming-read peak; it takes 31.7 ms. Storing `lm_head` and the HyperConnection down matrices in a lossless 12-bit form took
  477 MB off it, with the same output tokens.
- **Decode with DFlash2** is ahead of vLLM's on each of the six tasks (code, arithmetic and prose at 4,000 and 16,000 tokens), by 5 to 37%, and 13% on average. vLLM is timed at an
  HTTP client and sparkforge inside its process, which favors sparkforge by an amount not measured.
- **Time to first token:** a cold 16K prompt takes 2.53 s, 1.86× faster than vLLM without speculation and 1.69 times the
  1.5 s target. That is `13c9de0`, where a layer's two HyperConnection mixers store their streams once (SHA-1621); `main` before it, `28d236a`, took 2.55 s in the same session. It has the PLE table on disk. Text that repeats less took 0.18 s longer than this prompt at `f0842da` (3.21 against 3.03 s),
  because more of the PLE table is read from the SSD. `--ple resident` keeps the table in GPU memory and copies the rows there:
  the prose prompt then took 2.61 and 2.69 s against 2.81 s on disk at `7d9d957`, for 26.8 GiB more memory (SHA-1458). `--drafter` always does that, hence its 2.52 s. `generate` runs the prompt in chunks of up to 16,384 tokens. The GPU is never idle in a chunk, so only faster kernels can
  close the gap: the HyperConnection mixers took a third of it and the routed experts 28% at `f0842da`
  ([docs/performance.md](docs/performance.md), section 1).
- **Prompt kernels timed alone** at 16K: the MoE layers 945 ms
  over 48 layers (their routed experts 800 ms, without the quantizer they now share with the shared expert, against 1,766 ms in vLLM for a 14,568-token prompt, so about 2.4× less per
  token), the HyperConnection mixers 0.63–0.64 s, QSA attention about 0.19 s, Gated DeltaNet 126 ms, the embedding and PLE
  stage about 22 ms, and the MXFP8 projections at 163–179 TFLOP/s, except the shared expert's down projection at 112.
- **Checked on the checkpoint** (SHA-1361, `68e7b0e`): given the same rows, every GDN, QSA and MoE layer of a prompt chunk matches decode's
  kernels with the same rounding, for prompts of 1, 100, 1,024 and 16,384 tokens and for the token after a full 16,384-token
  chunk. A prompt's output can differ from run to run at temperature 0, because the routed experts' rows are added in the order they finish in. On this checkpoint a fixed order gives the same bits in every run,
  but `down` then takes 21.1 ms a layer at 16K instead of 7.8 (SHA-1477), so it is an option, `--repeatable`, and not the default.
- **Decode checked against Hugging Face's model code** (SHA-1225, `660cca7`): `sparkforge gate` passes on both prompt sets, 12 prompts
  and 6,677 judged positions. Decode picks the float32 reference's top token at 94.4% and 95.0% of them, and Hugging Face's own BF16 run at 94.3% and 94.9%.
  Every layer's error is within the gate's limit. Not covered: prompt chunks, positions past 2,560 and speculative decoding. Of
  seven bugs planted in a copy of Hugging Face's code, the gate fails six and misses one, an indexer that keeps half its tokens (SHA-1496).
- **Speculative decoding** (SHA-884, SHA-1545, SHA-775, SHA-1484, SHA-1432, SHA-1493): on the fleet's 8 A/B prompts
  `generate --drafter` (the DFlash2 checkpoint) decodes at **70.0 tok/s** (46.5 to 94.5 by prompt) at `28d236a`. With the prompt fed token by token, a fixed 5 drafts a round read 63.8 and
  `--mtp 3` (the checkpoint's own MTP layer) 55.8, both with the same output ids as plain decode (31). vLLM does 60.9 with DFlash2
  and 51.6 with its native MTP k=4, each at best over its sessions. Its rate includes HTTP streaming and sparkforge's does not, and the two engines ran on
  different days. At 5 drafts the gain over MTP is on code and arithmetic; on prose and chat the two are about level.
  By default the drafter's confidence now chooses 2, 4, 6 or 7 drafts every round (SHA-1545). Against a fixed 5 that is **7.8% faster** on the six of those prompts with a
  pair of undisturbed runs (74.5 against 69.1 tok/s). On six prompts of 4K and 16K tokens it was 10.3% faster than 5 drafts run through the same graphs
  ([docs/performance.md](docs/performance.md), section 1).
- **First token with `--mtp 4`** (SHA-1433): 2.80 s for a 16K prompt and 0.93 s for 4K, 2.5–2.7% later than without
  speculation (at most 4.2–5.5% if both kept the PLE table in memory). Timed at `2f4c448`, before SHA-1457 made the 16K prompt about 0.1 s faster. The draft layer now computes only its caches, 2,048 positions at a time; before, it took 4.5 s and 1.1 s.
- **Merged:** the Flash Next runtime (SHA-774), the QSA attention rewrite (SHA-915), PDL (SHA-948), 12-bit storage
  (SHA-916), kernels for 2 to 8 rows at once (SHA-979, SHA-1432), the prompt kernels above, prompt chunks in `generate`, and
  speculative decoding with the MTP layer (SHA-775) and with DFlash2 (SHA-884), its draft count chosen every round (SHA-1545).

What each kernel is, how fast it is, and what changed it: **[docs/kernels.md](docs/kernels.md)**.

## Why specialize per model

General engines ship kernels that read shapes at runtime and dispatch to a fixed set of tile configs
that were mostly tuned for datacenter GPUs. On GB10 that leaves performance on the table, for three reasons:

1. **Different tensor-core ISA.** SM121 has warp-level `mma.sync` (BF16, FP8, and block-scaled FP4 via
   `kind::mxf4nvf4`). It has **no** `tcgen05`, TMEM, or WGMMA, so FlashAttention-4 and CUTLASS's flagship
   Blackwell kernels do not apply ([SM121 hardware facts](https://github.com/sovereignbrah/gb10-inference-wiki/blob/main/17-sm121-hardware-facts.md),
   [sm121-kernels architecture guide](https://github.com/blake-snc/sm121-kernels/blob/master/docs/sm120_architecture_guide.md)).
2. **Small on-chip budget.** 48 SMs and about 99 KB of shared memory per block (101,376 B opt-in), 24 MB L2
   ([GB10 core facts](https://github.com/sovereignbrah/gb10-inference-wiki/blob/main/science/core.md)).
   Tile shapes that fit on H100/B200 don't fit here.
3. **Decode is bandwidth-bound.** 273 GB/s nominal LPDDR5X ([NVIDIA DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)),
   262.6 GB/s measured as a streaming-read peak on spark-5 and about 200–247 GB/s in typical kernels
   ([GPUwerk measurements](https://gpuwerk.com/dgx-spark/guides/dgx-spark-memory-bandwidth-measured/)).
   Every decode kernel has to keep DRAM busy across all 48 SMs, and the right grid depends on N, K, and GQA ratio.

When `N`, `K`, `head_dim`, `GQA group`, and `hidden` are `constexpr`, NVRTC can fully unroll loops, keep
per-lane state in registers, and remove bounds checks. The planner makes the launch-shape decisions
that would otherwise be runtime heuristics.

## What exists on `main`

| Module | Role |
|---|---|
| `config.rs`, `modules.rs` | Parse HF configs (Llama/Qwen/Mistral-style dense, Qwen3-MoE/Mixtral aliases, `qwen4_exp` hybrid, `quantization_config`, Llama 3 `rope_scaling`) into a `ModelSpec`, and resolve each tensor's weight format from the checkpoint's module identities. Most inputs it cannot plan correctly are errors, not silent defaults; a few (Qwen3 q/k norm, `attention_bias: true`) produce a plan with a warning in the `plan` notes and wrong output until implemented (see "Not supported yet"). |
| `target.rs`, `plan.rs` | GB10 hardware model, and the planner: every linear, decode GEMV grids, prefill GEMM and attention tiles, flash-decoding splits, memory budget and decode roofline. |
| `codegen.rs` | Emits `model.cu` + `gemm_tiles.cuh` with shapes baked in, plus `manifest.json` (entry, grid, block, dynamic smem, args). |
| `runtime.rs`, `forward.rs`, `prefill.rs` | NVRTC compile for `sm_121a`, kernel loading via `cudarc`, and the dense decode step captured as one CUDA Graph per step plus chunked prefill. |
| `verify.rs` and the host-side checks `fp4.rs`, `mx8.rs`, `hc.rs`, `gdn.rs`, `qsa.rs`, `moe.rs` | Run every generated kernel on random inputs, diff against an f64 CPU reference, and time it with weights rotated out of L2. A generated kernel with no covering check fails `verify`. |
| `weights.rs`, `device_weights.rs`, `load_plan.rs`, `repack.rs`, `inventory.rs` | Open safetensors checkpoints (single file or sharded), validate every tensor against the plan, copy into GPU memory behind a `MemAvailable` guard, repack NVFP4 for the decode GEMV. The Flash Next inventory checks all 301,593 tensors of the reference checkpoint. |
| `reference.rs`, `tokenizer.rs` | Scalar CPU reference for one dense decode step in f64, and a byte-level BPE decoder. |

Generated kernels, grouped (the catalog with details is in [docs/kernels.md](docs/kernels.md)):

- **Dense:** `rmsnorm`, `rope_kv_append`, `residual_add`, `silu_mul`, `embed_gather`, `argmax_advance`, BF16 decode GEMVs,
  GQA-aware flash-decoding attention, BF16 prefill GEMMs, FlashAttention-2-style prefill attention.
- **Quantized GEMVs:** NVFP4 (W4A16, dense and grouped experts, deterministic split-K) and MXFP8 (W8A16, fused input projections).
- **Flash Next:** HyperConnection mixer, Gated DeltaNet recurrence with the conv1d epilogue, QSA indexer, MoE router and the
  three-launch MoE layer.

## Usage

```bash
cargo build --release
./target/release/sparkforge plan configs/llama-3.1-8b.json
./target/release/sparkforge plan configs/qwen3-30b-a3b.json --format nvfp4 --ctx 65536
./target/release/sparkforge plan configs/qwen3.8-flash-next-nvfp4.json   # hybrid: 34 op classes; lm_head and the HC down linears in lossless 12-bit rows: 6.86 GB/token context-free
./target/release/sparkforge plan configs/qwen3.8-flash-next-nvfp4.json --bf16-storage checkpoint   # every BF16 matrix as stored: 7.34 GB/token context-free
./target/release/sparkforge emit /path/to/model/config.json --out build  # -> build/<hash>/{model.cu,gemm_tiles.cuh,plan.json,manifest.json}
./target/release/sparkforge gaps configs/inkling-2-mini.json --json gaps.json   # every reason it can't be planned + every key the parser doesn't read
cargo test

# On a Spark:
cargo run --release --features cuda -- load configs/llama-3.1-8b.json --cuda-include /usr/local/cuda/include
cargo run --release --features cuda -- verify configs/llama-3.1-8b.json --bench   # correctness + timing per kernel
cargo run --release --features cuda -- verify configs/llama-3.1-8b.json --bench --json verify.json   # same, plus every row, the pass and the host/GPU/driver/commit as JSON
cargo run --release --features cuda -- verify configs/inkling-2-mini.json --allow-gaps   # check the plannable part of a config that still has gaps; lists what it skipped, result partial
./target/release/sparkforge weights /path/to/checkpoint          # validate a safetensors checkpoint (host only)
cargo run --release --features cuda -- verify-weights /path/to/checkpoint   # GEMVs on the real weights vs f64
cargo run --release --features cuda -- generate /path/to/llama-3.1-8b --tokens 128000,791,... \
    --steps 48 --check 3 --tokenizer tokenizer.json --bench-ctx 1024,4096,32768 \
    --bench-prefill 2048,8192   # prompt in one prefill pass, then greedy decode, one graph per step
cargo run --release --features cuda -- generate /path/to/qwen3.8-flash-next-nvfp4 --tokens 128000,791,... \
    --steps 48 --bench-prefill 4096,16384   # Flash Next: prompt in chunks of up to 16,384 tokens; --token-by-token feeds it through the decode graph
cargo run --release --features cuda -- generate /path/to/qwen3.8-flash-next-nvfp4 --tokens 128000,791,... \
    --steps 256 --mtp 3 --json spec.json   # Flash Next speculative decode: 3 MTP drafts a round, checked in one 4-row pass; tok/s and acceptance by draft position
cargo run --release --features cuda -- generate /path/to/qwen3.8-flash-next-nvfp4 --tokens 128000,791,... \
    --steps 256 --drafter /path/to/Qwen3.8-Flash-Next-DFlash2   # the same with 2 to 7 drafts a round from the DFlash2 checkpoint, chosen every round: the fastest
    # Llama: add --json bench.json for every timed step's ms (CUDA events), the median, tok/s and ceiling per context
( set -euo pipefail   # any failure (mktemp, request writer, engine) stops before grading
  t=$(mktemp -d)   # a new private directory, so the transcript can't be an existing file or link
  ./target/release/sparkforge gate --oracle oracle/out --held-out oracle/judge_out --requests \
    | ./target/release/sparkforge generate /path/to/llama-3.1-8b --serve-steps > "$t/answers"   # the engine answers every request
  ./target/release/sparkforge gate --oracle oracle/out --held-out oracle/judge_out --answers "$t/answers" --json gate.json )   # correctness gate, below
```

`--serve-steps` also takes a Flash Next checkpoint: it replays the decode graph that `generate` runs, one forced token at a
time (prefills too), and reads the layer boundaries out of its arena afterwards, so no kernel is added to the step.

`gate` judges any engine that speaks the step pipe (`generate --serve-steps`, protocol in `src/serve.rs`)
teacher-forced over an onboarding oracle bundle's prompts. `--requests` prints the request lines: for each prompt,
a prefill of its first token, then one decode per token with activations, each naming the next token so the engine reports
its logprob. The last names the prompt's first token: nothing is compared there, but the pipe answers `null` when a
logit isn't finite, which fails the set, and the echoed tokens tie the answers to these prompts. Before printing
anything, `--requests` grades the reference's own run on the gate's own path and requires a PASS, so a bundle the gate
can't judge is refused before an engine runs. No request depends on an answer, so the
engine can answer them all from a pipe. `--answers` reads the engine's answers, one line each, and compares its
top-1 tokens, next-token logprobs and the residual stream at every layer boundary with the oracle's reference.
The gate never runs the engine: its deadline and exit status belong to whoever runs it, so grade only after every
command before it succeeds, as the subshell's `set -euo pipefail` above does. Every limit comes from the
reference's noise floor, the difference between its two runs. Per-layer error and mean and p99 absolute logprob difference
may be 1.5 times the floor's (1/64 where that is zero). Top-1 disagreement may be 1.5 times the floor's too, and 96.5% agreement
always passes. The mean log-likelihood may differ by 3 standard errors: it is a signed average, so the floor's own value
can be near zero by luck, and its limit is taken from the floor's RMS logprob difference and the judged prompts' lengths instead. The per-layer error is the relative
RMS `‖engine − reference‖₂ / ‖reference‖₂` over a layer boundary's positions in every prompt of the set together, not the worst prompt's: one prompt's error depends on its content, so a worst-prompt limit is set by the hardest fixed prompt. The largest
element's error is printed beside it for information only: on bf16 activations it moves in whole steps of the largest
value, so one rounding flip there can put a correct engine over a limit that is itself one step. It exits 1 on FAIL, and with an error when the transcript
is short, holds extra answers, or breaks the protocol. The
metrics are `harness/src/sparkforge_harness/floor.py`'s. Because the pipe returns activations only for decode
positions, the limits come from a floor recomputed from the oracle's two reference runs over those same
positions. The gate first checks that the same computation over every position reproduces `floor.json`. An engine's error grows with position, so the floor must cover every position the gate judges: four of the fixed prompts reach the 256-token cut, and the oracle and the gate both refuse a held-out prompt longer than the longest fixed one. Every
bundle file is read only after its sha256 digest and size match the bundle's manifest. A golden dump from any
other engine is used by writing it in the oracle's format.

Example plan output (Llama 3.1 8B, BF16): weights 15.0 GiB, decode needs about 19.3 GB per token, so the
ceiling is about 12 tok/s at 235 GB/s. Attention runs 8 kv-heads × 12 splits = 96 CTAs. Prefill tiles land on
128×128×32, 3 stages, 48 KB smem. Qwen3-30B-A3B in NVFP4: about 5.4 GB per token, ceiling about 43 tok/s.

`--bf16-storage <checkpoint|bf12|auto>` (on `plan`, `emit`, `load`, `verify` and `generate`; default `auto`) chooses
how BF16 decode matrices are held in GPU memory. `bf12` and `auto` pack each eligible matrix while loading it into a
lossless 12-bit form (`src/bf12.rs`): a sign-and-mantissa byte per weight, a 4-bit exponent code against a per-row base, and a
side table for the few weights outside a row's window of 15 exponents. Its kernels rebuild each weight's BF16 bits in
registers, so the outputs are bitwise those of the BF16 kernels while a decode token reads three quarters of the bytes.
Eligible linears of a hybrid model: `lm_head`, when it is BF16 and not tied to the embedding, and the HyperConnection
down linears (`hc_down_inject` and `hc_down_final`, the down and injection matrices of each mixer), packed in the
layout their one-row kernel reads. An eligible matrix no 12-bit kernel takes (a head width not a multiple of 512, a
mixer of other than 4 streams, a mixer shape with no down kernel) fails planning by name under `bf12`; under `auto` it
keeps its stored form and BF16 kernel, and a plan note names it and the reason. A model with no hybrid mixer plans the
same under `auto` as under `checkpoint`, which keeps every matrix as the checkpoint stores it. A matrix with more than
64 such weights in a row, or more than one per 512 overall, fails the load with a message naming it under either;
nothing falls back on its own (rerun with `--bf16-storage checkpoint`).

`--draft-head` (on `plan`, `emit`, `verify` and `load-weights`; off by default) adds a 4-bit (NVFP4) copy of a BF16
`lm_head` for a speculative drafter to read, quantized while the checkpoint loads. The model's own head is unchanged and
still picks every emitted token, so a worse draft costs an accepted token and never changes the output. On Flash Next the
copy is 357.6 MB, against 955.5 MB for the 12-bit head. `verify --drafter` reads the copy, and so does
`verify --mtp`. `generate --mtp` makes its own without this flag (`--mtp-draft-head`, below).

`verify <target config> --drafter configs/qwen3.8-flash-next-dflash2.json` checks the kernels of the DFlash2 block drafter
against the target, and with `--bench` times its draft pass: 6.0 ms for 4 drafts with `--draft-head`.
`verify-weights <target> --drafter <dir> --recording <dir>` compares the drafter with vLLM's recorded outputs.
`generate --drafter <dir>` decodes with it (below).

A prompt's HyperConnection combine and down product run in one kernel. That makes a 16,384-token prefill about 0.14 s faster,
but it rounds at a different point than decode does. It became the default after a full accuracy benchmark (SHA-1430): on GSM8K
it scored 0.30 points less than the exact kernels (at most 0.94 with 95% confidence), and on 500 long prompts 2.00 points more
(at most 1.06 less). `--hc-exact` (on `plan`, `emit`, `verify` and `generate`) runs the exact kernels, which round as decode does.

"Done" for a kernel means `verify <config> --bench` passes on a GB10, with the host, CUDA version and
numbers recorded in the PR. CI has no GPU: it runs only
`openspec validate --all --strict`, `cargo test` and `cargo check --features cuda`.

## Not supported yet (rejected or flagged, never silently wrong)

- Rejected at parse time: `rope_scaling` other than `llama3` (yarn, dynamic, linear, longrope); MLA attention
  (`kv_lora_rank`, DeepSeek V2/V3); GPTQ/AWQ with per-channel scales (`group_size: -1`); modelopt quant
  algorithms other than NVFP4 and MIXED_PRECISION; any other `quant_method`; hybrid linear-attention models other
  than `qwen4_exp`; partial rotary on dense models. `--format` overrides the quantization check.
- Qwen3.8 Flash Next (`qwen4_exp`) has an experimental batch-one text path in `generate`.
  It runs a CUDA graph per token with a disk-backed PLE gather before each replay. Pass
  `--temperature 0.8 --seed 42 --repeatable` for reproducible sampling, or omit the seed to draw a new one.
  The default temperature of 0 selects greedy decoding. Full-checkpoint
  parity and throughput are pending. `weights` checks the checkpoint tensor by tensor, and
  `load-weights` copies its weights into GPU memory.
- `generate --mtp K` (K from 1 to 4) decodes Flash Next speculatively with the checkpoint's MTP layer (SHA-775). Each
  round drafts K tokens, checks them in one K + 1-row pass of the target, and keeps the drafts up to the first one the
  target disagrees with, plus the target's own next token; the round runs as captured CUDA graphs, and the host reads
  the emitted tokens once per batch of up to 8 rounds.
  - Greedy output is plain decode's, token for token, from the same prompt state. A GPU test checks this on a small
    random checkpoint; it is opt-in, as the other GPU tests are:
    `SPARKFORGE_TEST_SPECULATE=1 cargo test --release --features cuda --test verify_program a_speculative_run_matches_plain_decode_on_gb10`. Above temperature 0 the drafts are accepted by rejection sampling, and `--seed` makes a run
    repeatable with `--repeatable` or `--token-by-token`. Without either, prompt chunks are not bit-repeatable (the MoE down adds rows
    with atomics), so a chunked run with the same seed can differ at a near tie.
  - `--mtp-index-share on|off`: whether drafts after the first reuse the first draft's indexer selection. The default
    is the checkpoint's `index_share_for_mtp_iteration`, and on when the checkpoint does not set it, as vLLM serves the
    model.
  - `--mtp-draft-head on|off`: whether drafts are scored with a 4-bit copy of `lm_head`, made while the model loads
    (0.36 GB more GPU memory), instead of the full head. On by default. The full head still checks every draft, so
    from the same prompt state greedy output is the same either way. Prompt chunks, the default, do not repeat that state
    bit for bit, so two chunked runs can differ at a near tie; use `--repeatable` to compare the settings exactly.
    On Flash Next the copy takes 10.4 to 11.8 ms off a round of about 75, with the same acceptance. A model that cannot
    have the copy uses the full head and says why.
  - Speculation needs the PLE table resident in GPU memory (`--ple resident`, the default with `--mtp`). With
    `--ple disk` it is turned off with a message, and decode runs one token a step. Resident, the load copies about
    105 GB and left 17.7 GiB of MemAvailable on spark-5 (probes `runs/2026-12-27-SHA-775-ple-resident-fit`), so
    nothing else large fits beside it.
  - The prompt goes in as chunks, then the MTP layer's caches are filled in blocks of 2,048 positions; with `--token-by-token`
    the prompt goes in one position at a time and the MTP layer's caches are filled in groups of 8, then singly for what is left over. `--check`, `--bench-ctx` and `--bench-prefill` are refused with `--mtp`.
  - It prints the time to first token and the MTP prefill's part of it, decode tok/s over the tokens after the first,
    rounds and replays, mean tokens emitted per round, the acceptance rate at each draft position, and the output ids.
    `--json` writes the same fields: `ttft_ms`, `mtp_prefill_ms`, `decode_tokens`, `decode_secs`, `decode_tok_s`,
    `rounds`, `replays`, `mean_emitted_per_round`, `acceptance`, `accepted_by_round` (drafts each round accepted) and `output`, beside `drafts`, `index_share`,
    `temperature`, `seed`, `prompt_tokens` and the host environment (`env`). `seed` is there only when sampling
    (temperature above 0), and `mtp_prefill_ms` only with the prompt in chunks (with `--token-by-token` the MTP
    prefill runs beside the target's steps and has no time of its own).
  - Its speed and acceptance on the fleet's 8 A/B prompts are in `docs/performance.md` section 1.
- `generate --drafter <dir>` decodes Flash Next the same way with drafts from the DFlash2 checkpoint in `dir`
  (`incoai/Qwen3.8-Flash-Next-DFlash2`) instead of the MTP layer (SHA-884). The two options exclude each other.
  - `--drafts auto`, the default, checks 2, 4, 6 or 7 drafts a round, whichever the drafter's confidence in its own drafts says gives the most tokens a
    second (SHA-1545). `--drafts K` (1 to 7) checks K every round. `--drafter-block ROWS` (K + 1 to 8, default 8, as trained) is the rows
    of the drafter's block. With a fixed count, code and arithmetic do best with 5 to 7 drafts, prose and chat with 3.
  - Greedy output is plain decode's from the same prompt state, checked on the real checkpoint by
    `the_checkpoints_rounds_match_plain_decode_on_gb10` (run with `--ignored`) in `tests/block_round.rs`. As with `--mtp`, two runs with the prompt in chunks can
    differ at a near tie without `--repeatable`.
  - Filling the drafter's cache from the prompt takes milliseconds, where the MTP prefill takes seconds on a long prompt: a
    16,000-token prompt reached its first token in 2.8 s with `--drafter` and 7.0 to 7.2 s with `--mtp 3`, both timed when prompt chunks still
    read their PLE rows from the SSD. They now copy them on the GPU, which has not been timed with either.
  - `--mtp-draft-head`, `--ple`, `--token-by-token` and `--json` work as with `--mtp`. The report adds `drafter` and `block_rows`, and leaves out
    `index_share` and `mtp_prefill_ms`. The drafter takes 1.33 GiB more memory.
- Flagged in `plan` notes, output wrong until implemented: Qwen3 per-head q/k RMSNorm (`q_norm`/`k_norm`, SHA-747),
  q/k/v projection bias (Qwen2, `attention_bias: true`).
- Ignored today: sliding-window attention (Mistral v0.1) and DeepSeek-style dense-first layers.
- `sparkforge gaps <config>` lists all of the above for one config instead of stopping at the first, plus every
  config key the parser doesn't read (apart from a short list of decode-neutral keys such as token ids and
  training-only settings), a model family no shipped config covers, and the vision tower as out of scope. The dense
  path accepts any `model_type`, so a model like Inkling 2 Mini parses today with its sliding windows, softcaps and
  looped layers ignored; `gaps` is how that shows up. `--json` writes the report for the onboarding harness. Each
  record gives its kind, config path, value and reason, and `blocking`: an unknown family, a rejection and an unread
  key block planning; a flagged feature the planner accepts (Qwen3's `qk_norm`) and the vision tower are
  informational and stay in the report.
- `verify <config> --allow-gaps` checks what can be planned while those gaps remain, for the onboarding harness's
  staged gap fixes. It plans the config without each rejected feature that has a plain form: `kv_lora_rank` (planned
  as grouped-query attention), an unsupported `rope_scaling` or `rope_parameters` type (unscaled RoPE, same
  `rope_theta`), and, on a dense model, a partial rotary factor (full rotary), an unsupported `quantization_config`
  (BF16) and non-full `layer_types` (all full attention). It then checks every generated kernel with the coverage
  guard, lists every blocking gap record as skipped (before any GPU work), and marks the result partial (`partial`
  and `skipped` in `--json`; each skipped record gives its kind, path and reason but not the config value, which
  may be anything an unread key holds). A gap with no plain form, such as zero KV heads or a missing hybrid field, still stops it. It exits
  non-zero on any failing check. Plain `verify` still fails on the first gap.

  A kernel planned in place of the model's own is a *stand-in*. Every kernel the generator names is classified
  (`gaps::facets`): MLA and non-full `layer_types` replace the whole attention block (the q/k/v or QSA input
  projections, RoPE and the KV-cache write, attention, and the output projection, decode and prefill); a rope rule
  replaces the kernels that apply RoPE; an unsupported quantization replaces every kernel that reads a weight matrix
  or an embedding table, every kernel that reads a short-convolution filter unless the format is known to quantize
  only linear layers or expert weights (`awq`, `bitsandbytes`, `fp8`, `mxfp8`, `nvfp4`, `mxfp4`, or
  `compressed-tensors` whose schemes all target only `Linear`; `gaps::quantization_keeps_filters`), and every kernel
  that reads a vector weight (a norm, a GDN gate parameter) unless the format is one of those or `gptq` or
  `modelopt`, which may quantize a convolution but no norm (`gaps::quantization_keeps_vectors`). A kernel the table doesn't know is a stand-in under every rule,
  and a host test fails until it is classified; another perturbs what each removed feature governs and checks that
  every kernel that changes is a stand-in. Whenever a feature was removed, the
  decode and prefill step checks run stand-ins too. Their rows read `stand-in` instead of `yes` (`NO (stand-in)`
  when they fail, which still fails the run) and carry `stand_in: true` in `--json`; none counts as verified. So a
  partial pass covers only the kernels the model really runs.

  An unread key removes nothing, but the plan ignores whatever it asks for, so a row it may change checks the
  model's own kernel without it. Such a row reads `unknown` (`NO (unknown)` when it fails, which still fails the
  run), carries `behaviour_unknown: true` in `--json`, and is not counted as verified either. Any unread key may
  change the decode and prefill step checks. A key whose effect is known changes only its kernels
  (`final_logit_softcapping`: the kernels that produce or read the logits); any other unread key may change every
  row, so none is verified. A family no shipped config covers (an `unknown_family` gap) is the same as such a key:
  every row checks the kernels against the planner's math, which nothing has checked against that family, so every
  row reads `unknown`. A row that is a stand-in reads `stand-in`.

  After the table, "Not implemented for this model yet" lists each skipped gap as the work it leaves: a removed
  feature with what was planned in its place and its stand-in kernels, an unread key with the rows it marks
  unknown, or a family nothing has checked the planner's math against, with the rows it marks unknown. A last line
  counts the verified checks, the stand-ins, the checks whose behaviour for this model is unknown and the open gaps.
  `--json` gives `verified`, `stand_ins` and `behaviour_unknown`, and each skipped record adds `replaced_by` and
  `stand_in_kernels`.

## Roadmap

Tracked in the Linear project "sparkforge"; the umbrella issue is SHA-914 (beat vLLM, SGLang and DGPP on Flash Next
decode and time to first token). In order of tokens/s at stake:

1. **Done:** the Flash Next runtime (SHA-774), the QSA attention rewrite (SHA-915) and PDL (SHA-948).
2. **Close the decode byte budget:** 12-bit storage is in (SHA-916), and so are the HyperConnection and router work (SHA-941,
   SHA-942). Open: MXFP8 wave tails (SHA-943). No version of MoE gate/up and down tried in SHA-804 was faster. A
   `gemv_gdn_in_proj` with 960-thread, 15 KB blocks was faster alone but slowed the step, so it was not built (SHA-974).
3. **Speculative decoding:** the MTP layer (SHA-775) and DFlash2 (SHA-884) are in, with the draft count chosen every round by default (SHA-1545).
4. **Flash Next prefill:** the prompt kernels are merged (SHA-757, SHA-759, SHA-776, SHA-777, SHA-778, SHA-1360, SHA-1364) and
   `generate` runs them: a cold 16K prompt takes 2.53 s (SHA-1361, SHA-1430, SHA-1457, SHA-1588, SHA-1597, SHA-1621; vLLM: 4.70 s). Left: kernels 1.69 times as fast. Target: under 1.5 s.
5. **Serving:** tokenizer, chat template and parsers (SHA-779), an OpenAI-compatible server (SHA-780).
6. **Autotune** (SHA-752), **paged KV and small batches** (SHA-753), **multi-Spark tensor parallel** over ConnectX-7 (SHA-754).
7. **Model onboarding harness** (SHA-921 and its children): point sparkforge at a new model and let agents bring it in against a fixed judge.

## Design rules

- Every number the planner uses comes from the config or `target.rs`. No per-model hand-tuning in code.
- Plan against measured bandwidth (235 GB/s), not the 273 GB/s spec.
- Use `sm_121a`; the `a` suffix is required for block-scaled FP4 MMA.
- No datacenter-Blackwell assumptions: no `tcgen05`, TMEM, WGMMA, clusters larger than 1, or TMA multicast.
- Keep the GPU budget below `MemAvailable` (about 114 GiB). Pinned allocations bypass the OOM killer, and running
  out freezes the node instead of returning a CUDA error.

## Process

Specs live in `openspec/specs/` (what each capability does today) and in-flight proposals in `openspec/changes/`;
see [CLAUDE.md](CLAUDE.md) for the workflow. Experiment inputs and saved GB10 runs behind the numbers live in the
private `sparkforge-probes` repo, one directory per ticket.
