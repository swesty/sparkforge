# Design

## Context

The fork's decode path for one GDN layer, read from the spark-5 serving container (vLLM `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`, with `causal_conv1d.py`, `third_party/flash_linear_attention/ops/fused_recurrent.py` and `layernorm_guard.py`), uses the non-interleaved layout (separate q, k, v, z, a and b weights). The steps are:

1. The input projections write BF16 `mixed_qkv`, `z`, `a` and `b`.
2. `causal_conv1d_update` convolves each of the 10,240 q, k and v channels with its 4 BF16 taps over its 3 stored inputs and this one, applies SiLU and writes BF16. The conv state keeps the BF16 inputs.
3. `fused_recurrent_gated_delta_rule_packed_decode` (with `use_qk_l2norm_in_kernel`, `scale = 128^-1/2`) computes the L2 norms, the gates and the delta rule on the FP32 state `[HV][V][K]`, and writes the BF16 core output `o`. The key head of value head `hv` is `hv / 3`.
4. `layer_norm_fwd` in RMS mode with `z` and `norm_before_gate` computes `o rstd w act(z)` per 128-wide head, with `eps = rms_norm_eps`. The activation is the config's `output_gate_type`, which is `sigmoid` for Flash Next.

Steps 1, 2 and 4 materialize BF16 tensors, and those are the rounding points. The checkpoint stores `A_log`, `dt_bias`, the conv taps and the norm weight in BF16.

## Decisions

### 1. The conv goes in the GEMV epilogue, the L2 norm and gates in the recurrence

The conv is per channel, so lane 0 of each GEMV warp applies it to its row after the reduction. Lane 0 loads the row's taps and state before the dot product, so their latency hides under the weight stream. The GEMV keeps its one-row-per-warp structure and its bandwidth: 246–249 GB/s measured, against 244–245 GB/s without the epilogue.

The L2 norm needs all 128 rows of a head, which span 16 CTAs of the GEMV. The recurrence already loads each head's q and k (256 bytes), so it computes the norm there, as the fork does. The gates are per value head, and are computed there too.

### 2. One CTA per value head, 16 warps of 8 rows

Each warp owns 8 rows of its head's state, and each lane holds 4 consecutive key dimensions of each row (one 16-byte load per row). All 8 loads are issued before any arithmetic, which puts 64 KB in flight per SM.

The kernel follows the fork's order. It decays its slice of the state (`e h`, in registers), reduces `a = (e h) k`, updates and stores `h' = e h + d k`, then reduces `o = h' q` from the updated state. Two details matter:

- Decaying first keeps the reductions finite whenever `e h` is: reducing the undecayed state would overflow FP32 for a state near 2^126 that a strong decay brings back into range.
- Reducing `o` from `h'` keeps every term `h'` keeps. The reassociated `o = (e h) q + d (k q)` saves no shuffles, and it can lose a small term next to a large one that `d k` then cancels: the output becomes 0 where `h' q` is not.

`verify` runs both cases. The gated norm's sum of squares is rescaled by exact powers of two when a warp's largest output reaches 2^57, so finite outputs whose squares pass FP32 (from a 2^80 state, for example) still normalize. The fork's norm squares in FP32 and returns zero there. Below 2^57 the arithmetic is the plain sum.

The 48 heads fill the 48 SMs once. In the prototype, 8, 16 and 32 warps all measured 29.4–30.9 µs; 16 warps uses 64 registers with no spills in the prototype and 74 in the final kernel, which also has no spills. The gated norm reduces the 128 BF16-rounded outputs through shared memory.

### 3. Two state pointers per kernel

`conv_in`/`conv_out` and `state_in`/`state_out` may be the same buffer, or two slots so that the previous state survives for rollback. Each thread reads its own elements before writing them, so neither pair is marked `__restrict__`. `verify` exercises both modes.

### 4. Op classes fold, bytes stay

`gdn_conv1d` (the conv state read and written, plus the taps) folds into `gdn_in_proj`, and `gdn_gated_norm` into `gdn_recurrence`. The folding happens only when the plan exists. If any shape precondition fails, both ops stay their own `planned` classes, and `gemv_gdn_in_proj` stays a plain MXFP8 GEMV.

### 5. Accuracy contract and the 1,000-step check

The recurrence accumulates in f32 and keeps an FP32 state, as the fork does. The f64 reference keeps an f64 state and rounds `o` to BF16 where the fork does. When the f32 and f64 values of `o` fall on either side of a BF16 rounding boundary, `o` differs by one BF16 ulp (at most 2^-7 relative). The output `y` then differs by up to that plus its own half ulp, at most about 1.2e-2, which is inside the 1/64 tolerance. Measured: 9.2e-3 over 1,000 steps x 6,144 outputs.

The state drift stays near f32 rounding. The delta rule is a contraction (`exp(g) < 1`, `beta` in (0, 1), unit `k`), so errors do not grow.

## Risks

- **Output error margin:** 9.2e-3 against 1.56e-2. The bound in decision 5 is about 1.2e-2, so a different seed cannot exceed the tolerance unless the kernel is wrong.
- **Shape coverage:** only key heads of 128 are planned. Other Qwen GDN models with 128-wide heads fit, and anything else stays planned.
