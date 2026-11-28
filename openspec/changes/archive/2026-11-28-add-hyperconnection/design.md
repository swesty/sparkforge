# Design

## Context

The fork's `GatedResidual` (vLLM `qwen4_exp/nvidia/hyperconnection.py`, ops in `nvidia/ops/hc.py`, read from the spark-5 serving container) defines one mixer per call. The Flash Next model calls them as follows:

- **First mixer** (layer 0's attention mixer): `mix` only, a grouped RMSNorm of the state with no combine.
- **PLE layer:** combines on its own, adds the PLE embedding, then `mix`.
- **Every other mixer:** `combine_and_mix`, where the pending block output and injection logits from the previous mixer are combined into the state and then normalized.
- **Final mixer:** `combine_and_mix` with a 320-row down (no injection).

The materialized BF16 tensors set the rounding points: the combined state, the normalized streams, the down outputs, the scaled-SiLU bottleneck, the up logits, and the block input.

## Decisions

### 1. Two kernels per mixer

The down outputs feed every up output, so one kernel would need a grid-wide barrier. Two kernels keep both simple and deterministic. The prototype put a mixer at 60–62 µs, inside the 62 µs bar, and PDL (SHA-750) can overlap the boundary later.

### 2. Down kernel splits K by stream

The norm is per stream, so a CTA that handles one stream needs only that stream's state (5 KB), the block output (5 KB) and its norm weights (10 KB), instead of all 10,240 values.

- **Grid:** (ceil(N/8), 4). 324 rows give 41 x 4 = 164 CTAs and 1,312 warps, about 27 per SM.
- **Prefetch:** each warp loads its whole 5 KB row slice into registers before the prologue (10 x 16 B per lane, evict-first). The prototype showed the prologue costs only about 1 µs either way.
- **Merge:** the four stream partials go to an f32 workspace. The last CTA of a row block to arrive (an atomic counter, which it resets) sums them in stream order. The output is bitwise reproducible, and the kernel can run in a CUDA graph without clearing.
- **Injection rows:** rows 320–323 come from `block_inject_weight` through a second pointer. The checkpoint stores the two tensors separately, and the loader copies them as stored.

### 3. Up kernel: one warp per output, loads first

Output h needs rows s x 2560 + h for s = 0..3, which is 2.5 KB of weights.

- Each lane issues its one or two 16-byte chunks of all four rows before computing the scaled SiLU of the 320 down outputs into shared memory.
- It then computes the four dot products, rounds each logit to BF16, and accumulates sigmoid(logit) x normalized in f32.
- 16 warps per block measured the same as 8.

### 4. Combine and norm fold into the down op classes

The planner's `hc_combine_norm` (x96) and `hc_final_norm` (x1) become part of `hc_down_inject` (x96) and `hc_down_final` (x1). Each down op class takes the 4 bytes per residual element those ops counted, so the budget is unchanged. A hybrid manifest has one entry per kernel.

### 5. Timing per mixer

`verify --bench` times each kernel over rotated weight copies (max(8, 3 x L2)), and times a whole mixer as down then up back to back. The mixer row states its budget, 1.15 x weights / 245 GB/s.

## Risks

- **Margin:** the mixer is within about 1% of its bar. A slower day on GB10 (the Llama BF16 head read 236–239 GB/s this week, against 242–251 earlier) can push it over. PDL is the planned fix.
- **Rounding of the merged down:** the fork's cuBLAS GEMM accumulates in its own order; the kernel's order differs. Both accumulate in f32 and round once to BF16, so outputs agree within an ulp, not bit for bit. That is within the 1/64 check.
