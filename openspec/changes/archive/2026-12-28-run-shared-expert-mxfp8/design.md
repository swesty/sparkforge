# Design

## Context

See proposal.md for the motivation. Today `moe_prefill::layer` takes the shared expert as a `SharedLayer`, the BF16 copy
that `SharedBf16::build` makes, and launches two tiles that live only in the MoE-layer plan. The MXFP8 GEMMs for the same
two linears are already planned, generated and checked (`plan.mx8_gemm`, `prefill::Mx8Gemm`), and the chunk runner uses
that pair of host calls for the GDN and QSA projections.

What the inputs' precision should be, from the sources:

- Checkpoint (code: `configs/qwen3.8-flash-next-nvfp4.json`): the shared `gate_proj`, `up_proj` and `down_proj` of the 48
  layers are `MXFP8`, group size 32.
- vLLM on spark-5 (code: b12x 1.5.0 `gemm/blockscaled/_tuning.py`, `_automatic_a16`; the lane sets no override): with
  `activation_mode` `auto` a packed MXFP8 linear keeps BF16 inputs for 8 tokens or fewer and quantizes them above that.
  So prompt chunks run quantized inputs there and single-token decode does not, which is what this change gives here.

## Goals / Non-Goals

**Goals:** one set of shared-expert weights in memory, and one MXFP8 GEMM path for all six linears.

**Non-Goals:** a new kernel. Every kernel launched already exists.

## Decisions

**D1. The layer plan holds the two MXFP8 GEMM plans.** `MoeLayerPrefillPlan::shared_gate_up` and `shared_down` become
copies of the entries in `plan.mx8_gemm`. The host-only checks (`check_layer`, `layer_launches`) need their N, K and
grids without an engine. If either linear has no MXFP8 plan the layer gets none, with a note. Looking them up by name at
launch was the alternative; it would move the failure from planning to the first call.

**D2. The caller builds the kernels once and passes them in.** A `SharedKernels` pair of `Mx8Gemm` is made from the plan,
the generated source and the engine, which `Mx8Gemm::new` checks against each other. The layer call then checks that
each one's plan equals the layer plan's. `LayerWeights::shared` becomes the four loaded buffers. Building
the pair inside every call would compare the whole source text 48 times a chunk.

**D3. The quantized rows get their own scratch.** Four buffers: values and scales of x, and of the activation,
54,067,200 bytes at 16,384 tokens. They would fit in the routed experts' intermediate (58,982,400 bytes), which is idle
until the shared stage ends. Not done: the checks read both back after the call, and 54 MB does not matter on this
machine.

**D4. The reference is staged at each rounding.** Rounding to E4M3 turns a BF16-sized difference near a threshold into a
whole step, so a reference that ran from x to the output in f64 would compare different codes. Each rounding is checked
byte for byte on the device's own input, and each product against f64 from the checked codes. The chain has no gap: x,
its codes, gate·up, the activation, its codes, down, the gated write. The routed experts are checked the same way.

**D5. The real-weight check gives decode the prefill's rounded inputs.** Decode's gate·up kernel runs a third time per
token, on x rounded to MXFP8, for the shared slot. The shared gate still comes from the run on x. Decode's down takes the
prefill's stored activation. Without this the check would report the rounding itself.

**D6. The layer bench times the shared stage whole.** The two GEMMs and the quantizer already have their own rows in the
same `verify --bench` run, timed alone after an L2 eviction. The layer bench's two BF16 GEMM rows go. The stage rotates
over copies of the MXFP8 bytes spanning 3 × L2: 15 copies of 5,068,800 bytes.

**D7. Before and after come from one session.** Two spark-5 directories, `main` at the branch point and this change, run
alternately, three runs each, through `tools/save-run.sh`, with nothing else building on the host. Only runs with
`gpu_shared: no` count.

## What this leaves on the table

All unverified arithmetic at 262.6 GB/s, for 16,384 tokens and 48 layers:

| idea | bytes it saves a layer | at most |
|---|---|---|
| `quant_fp4_rows` also writes the MXFP8 x (one read of x) | 83.9 MB | 15 ms |
| `silu_mul` writes E4M3 itself (no BF16 activation) | 41.9 MB | 8 ms |
| `silu_mul` and the gated write at the DRAM peak | none, only faster | 10 ms |

The last row compares 1.40 ms a layer (measured stage less its two GEMMs) with 1.20 ms for its 315 MB.

## Risks / Trade-offs

- [The prompt's shared expert loses input precision] → The largest effect is E4M3 rounding of inputs, as in vLLM's
  prefill. `load-weights --check-moe-prefill` prints the difference from plain decode on real weights, before and after.
- [The estimate mixes sessions, and back-to-back launches may differ from launches timed alone] → D7 measures the stage.
  If it is not faster, stop and report before opening the PR.
- [A scale byte outside 10 to 246 is no longer refused] → The hardware applies the byte, as for GDN and QSA. A read-only
  scan of the checkpoint's 48 layers records the range they hold.
- [The chunk runner's reference is being written in another session] → That session has been told. Whichever lands second
  merges `main` and rounds the reference's shared inputs.

## Migration Plan

One PR. Nothing outside `verify`, `load-weights --check-moe-prefill` and the chunk runner calls the layer, and `generate`
does not use the runner yet. Reverting the PR restores the copy.
