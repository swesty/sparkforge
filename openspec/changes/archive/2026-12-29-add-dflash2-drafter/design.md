# Design

## Context

See proposal.md for motivation. What this design starts from, at main `699cf2b`:

- **The checkpoint** (code: its `config.json` and safetensors header, revision
  `a22a1744e85c17364dcc54a6a420af7135d4c7f6`): 81 BF16 tensors, 1.21 GB. Five Qwen3-style layers (hidden 2,560, 32
  query heads over 8 KV heads of 128, q/k RMSNorm, SiLU MLP of 7,680) with two grouped convolutions each, a 12,800 to
  2,560 `fc`, and a selector with two 248,320 x 256 codebooks. No embedding and no `lm_head`.
- **The reference** is vLLM's `qwen3_dflash.py`, `qwen3_dflash2.py` and `spec_decode/dflash2/speculator.py`, read from
  the spark-5 lane's container (`0.1.dev21553+gab86b7073.d20261004`). The checkpoint is served with this code.
- **sparkforge has** BF16 width GEMVs for M = 2 to 8 (`plan_gemv_width`), a prefill GEMM generator (`gemm_source`),
  `silu_mul`, neox RoPE with K/V append, and flash-decoding attention for one causal row (`attn_decode_split`) (code).
  It has no attention over a block of rows, no convolution and no top-k over the vocabulary.
- **The config parser** rejects `sliding_attention` layers for dense models (code: `src/config.rs`), so the drafter
  cannot go through `ModelSpec` parsing as it is.
- **SHA-775 is rewriting `src/engine/`** and has not merged.

## Goals / Non-Goals

**Goals:**

- Drafts that match the reference on the real checkpoint, so vLLM's measured acceptance carries over.
- A draft pass near its bytes: with the 4-bit head 1,362 MB plus 42 MB of window K/V, 5.3 ms at 262.6 GB/s (7.6 with the
  12-bit head).
- An interface the engine can bind later without changing a kernel: fixed pointers, positions read from device memory,
  no host work between launches.

**Non-Goals:**

- Bitwise equality between block sizes, or with vLLM. The target verifies every draft, so a rounding difference can
  cost acceptance but cannot change the output.

## Decisions

**D1. A separate drafter plan and module.** `src/drafter.rs` parses the drafter's config into its own spec and plans its
kernels from the shared GEMV and GEMM planners. They compile as a second CUDA module in the same context, with
`dflash_` entry names. The alternative, adding the drafter to the target's `Plan`, would change every Flash Next plan
JSON and cache key, and collide with SHA-775's edits.

**D2. Block rows and drafts are separate parameters.** vLLM always runs a block of drafts + 1 rows. The checkpoint was
trained on 8. Rows attend to later rows, so a 5-row block and the first 5 rows of an 8-row block give different drafts,
and which one is accepted more often is unknown. Three more drafter rows add little memory traffic; three more verify
rows add 21.5 ms. The plan therefore takes both values, and the engine change measures them.

**D3. Context first, then the block, into one ring cache.** Each round appends K/V for the round's drafts + 1 verified
positions, committed or not, then the block appends its own rows from P on. Rejected positions are at or above P, so the
block overwrites them before attention reads them. This keeps the launch list fixed whatever was accepted. The ring
holds 2,064 positions: the window plus two blocks. The K/V weights of all five layers are also packed as one 10,240 x
2,560 matrix, so the context takes one GEMV instead of five, at the cost of 52 MB (vLLM does the same).

**D4. The 2,560-row matrices give each warp two rows, and shapes are chosen on the whole pass.** `fc`, `o_proj` and `down`
have 2,560 output rows. `plan_gemv` asks for 4 blocks per SM, which they reach only at one row a warp: 320 blocks, at most
192 of them resident, and half the weight bytes in flight per lane. With two rows a warp the grid is 160 blocks, and a
pass is 0.16 to 0.55 ms faster at 4 to 8 rows. Staged input limits how many are resident (one block an SM for `down` at 5 rows,
76,800 B, and two for `o_proj`), so the gain does not come from residency; the likely cause is the bytes in flight (inference). Activations are staged whole to 6 rows where they fit, and in tiles after.
Reading them through L1 and L2 is faster for most of the drafter's GEMVs alone, but slower for the overlapped pass, by 0.24 ms at 5 rows
for these three. So a shape is chosen by alternating whole passes in one process (sparkforge-probes `SHA-884-pass-pairs`). The
sums keep their order, so the output bits do not change. The rule lives in the drafter's plan (`block_shape`), so the
target's kernels stay as they are. Splitting `fc`
into one GEMV per tap would add BF16 roundings the reference does not have.

**D5. Prompt context goes through GEMMs.** The last 2,048 prompt positions go through `fc` and the packed K/V matrix as
BF16 prefill GEMMs, then the same norm, rotate and append kernel. Estimated under 50 ms (unverified), against a 16K
prefill target of 1.5 s. The taps for those positions take 52 MB of scratch.

**D6. Attention as two kernels, over 32 query rows per KV head.** One block per (KV head, window split) reads its keys
and values once for all 4 x R query rows; a second kernel merges the splits. This is `attn_decode_split`'s structure
with more rows and a per-row lower bound on position, and it is also vLLM's (`dflash_attn.cu`, Apache-2.0, credited in
the source). The split count is re-derived for 48 SMs rather than copied: vLLM's 56 KB block fits once per SM and its
128 blocks need three waves. Here a block streams its keys and values in tiles of 64 and keeps its output sums in
registers, so it takes 33 KB and three fit per SM: 8 heads x 18 splits, all 144 blocks resident at once. From 7 rows
the same block runs on the tensor cores (`mma.sync m16n8k16`): a pass is 0.14 ms faster at 8 rows, 0.01 to 0.07 at 7, and
no faster below, because that form starts about 10 µs a layer higher and grows less with rows. Attention
reads 8.4 MB a layer, 32 µs at 262.6 GB/s.

**D6a. Drafts are scored with the target's 4-bit head.** The 12-bit `lm_head` is 955.5 of the pass's 1,960 MB. The 4-bit copy is
357.6 MB and takes about 1.5 to 1.6 ms at 4 to 7 rows against 3.8. On 88 recorded drafts it keeps 73, from random target states, so a lower bound
(sparkforge-probes `SHA-781-draft-head`). It is the target's option, and the recorded-output check keeps the full head, because
the recording did. The copy's kernels gain the PDL wait every kernel of the pass needs. Their activations lose `__restrict__` and
`__ldg`, since ptxas may move such a load above the wait.

**D7. Small kernels are fused where the data already meets.** A layer runs: kernel projection, side-0 convolution, q/k/v
GEMV, norm + rotate + append, attention (two), output GEMV, side-1 convolution + residual + next norm, then the same
pattern for the MLP. That is 14 launches a layer and 77 a pass, with one that writes the block's cosines and sines for
every layer. All are chained with PDL in one graph, so only weights are `const T* __restrict__`: the compiler may move a load
through such a parameter above the wait. The
convolutions keep the reference's BF16 rounding of each coefficient, product and sum.

**D8. Top-16, then the selector.** One kernel finds each row's 16 best logits per vocabulary slice, a second merges them.
Ties go to the lowest id. The selector then scores 16 candidates against the chosen predecessor only, because greedy
decoding needs one row of the reference's 16 x 16 table. It accumulates in FP32, where the reference rounds to BF16; the
recorded-output check counts any draft this changes.

**D9. The tap is a mean over streams of an existing buffer.** Decode's mixer writes the combined residual of all four
streams, with the last block's output added, before its down projection. For tapped layer L that is layer L + 1's first
mixer. The tap kernel averages the streams of that buffer into the drafter's input. This change checks it alone; the
engine change places it.

**D10. Two references.** An f64 reference catches kernel mistakes but shares any misreading of the model, so the real
checkpoint is also compared with recorded outputs. A script in sparkforge-probes runs vLLM's own convolution, norm,
rotary and selector functions on the CPU, in a container from the lane's image with no GPU, on seeded taps and tokens. It
records each layer's output and the drafts. Taps from a real prompt come with the engine change.

The comparison is per stage, from the recorded input of each stage, because BF16 rounding in a different summation order
grows through five layers: a correct kernel can then change a draft whose two best scores are nearly equal. The full run
is still made, bounded and reported, so a real drift shows. Neither says how good the drafts are. The check that does is
part of the engine change: **accepted tokens per round must match vLLM's on the same prompts.**

**D11. The reference's BF16 rounding, not the dense kernels'.** vLLM's served kernels (code:
`csrc/libtorch_stable/pos_encoding_kernels.cu` and `layernorm_kernels.cu` at `ab86b7073`, and `qwen3_dflash.py`) differ
from sparkforge's dense decode in two places. The cosine and sine are rounded to BF16 before the rotation, for block and
context keys alike, where `rope_kv_append` uses FP32. The context and key norms round once, `bf16(x * inv * w)`, where
`rmsnorm` rounds `x * inv` first. The drafter has its own kernels for both, so the dense ones stay as they are.

The block's own norms are not that kernel in vLLM. They go through a compiled operator whose default on CUDA is the
native definition (code: `platforms/cuda.py`, `get_default_ir_op_priority`), which normalizes the residual sum before it
is rounded. The drafter's fused kernel normalizes the rounded sum and rounds once. The two differ by about one BF16 step
at most (inference from the arithmetic, not measured on the served path), which the recorded-output tolerance covers.

## Risks / Trade-offs

- [The draft pass is slower than 9.3 ms] → Task 5.2 measures it before any engine work. Each extra 5 ms costs about 7% of
  tok/s at 4 drafts; above about 20 ms, DFlash2 loses its drafting advantage over MTP and the ticket stops for a decision.
- [DFlash2 in sparkforge stays below vLLM's] → Expected with today's verify pass (52 against 60 tok/s, unverified).
  Drafting for up to 7 is supported so that a faster 6-to-8-row verify pass needs no drafter change.
- [Seeded taps hide an error that real taps would show] → The per-layer comparison covers every weight, and the engine
  change checks acceptance.
- [The recorded reference and the served code differ, since the lane uses Triton for some blocks] → Both branches round
  at the same points (code: `_grouped_conv` and its Triton kernel); the script records which one it ran.
- [A second module adds NVRTC time at start] → Only when a drafter is loaded.

## Migration Plan

Nothing changes unless `--drafter` is given. Removing the change removes the new files and the option.
