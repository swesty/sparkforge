# Design: a prefill kernel for Flash Next's Gated DeltaNet layers

Labels: **measured** on spark-5 (GB10, CUDA 13.0.88, driver 580.178.04, beside the vLLM lane), **code** in this repository,
**arithmetic**, **unverified**. Prototype, profiles and error runs: probes:SHA-778-gdn-prefill/. See proposal.md for why.

## Context

A GDN layer has 16 key heads and 48 value heads. Each value head owns a 128 × 128 FP32 state (code, `GdnPlan`). A token
decays the state, corrects it along its key, and reads it along its query, so tokens depend on each other in order. The
MXFP8 prefill GEMM for `gdn_in_proj` already writes a chunk's raw rows, `[T][16480]` BF16, without the convolution (code,
`src/prefill.rs`).

## Goals / Non-Goals

**Goals:** decode's results for any chunk length, with memory traffic close to one pass over the input and output.

**Non-Goals:** bitwise equality with decode. The block form adds the same terms in another order.

## Decisions

### D1. Sixteen tokens at a time, in block form

For a block with keys K, queries Q, values V, gates β, state H0 before the block, and λ_t the product of the decays up to t:

- `D = (I + L)^-1 (β (V - λ H0 K))`, `L[t,s] = β_t (λ_t / λ_s) k_s·k_t` for s < t
- `O = λ H0 Q + M D`, `M[t,s] = (λ_t / λ_s) k_s·q_t` for s ≤ t
- `H = λ_C H0 + Σ_s (λ_C / λ_s) d_s k_sᵀ`

This is the per-token rule solved for a whole block, not an approximation; only rounding differs. The matrix products run
on tensor cores. Blocks of 32 or 64 need more shared memory, and the kernel already uses 94,720 of 101,376 bytes; their
errors were no smaller in most cases (measured, CPU, `accuracy.out`).

### D2. TF32 state products, on raw keys and queries

| tensor-core operands, 16 tokens a block | worst output error | worst state error |
|---|---|---|
| TF32, raw K and Q (chosen) | 1.06e-3 | 4.4e-4 |
| TF32, normalized K and Q | 3.23e-2 | 7.3e-4 |
| FP32 everywhere | 2.0e-7 | 1.3e-7 |

Errors are over the token's largest output and the head's largest state value, before BF16 rounding (measured on the CPU,
409,600 tokens with decorrelated keys and fast decay, `accuracy_split_tail.out`). K and Q are BF16, so TF32 holds the raw
values exactly; their norms are applied afterwards in FP32. Rounding the normalized values instead gives the 3.23e-2, on
tokens whose output is far smaller than usual. BF16 for every operand is worse than TF32 in all six cases tried
(`accuracy.out`). TF32 `mma.sync` peaks at 57.2 TFLOPS against 28.0 for FP32 on CUDA cores (measured, `tf32_peak.out`).

### D3. One kernel, one CTA per value head, the state in registers

8 state warps own 16 rows each for the whole chunk, so the state crosses the memory bus once each way. 8 preparation warps
work one block ahead: they load, convolve, and build norms, gates, the inverse and M. The prototype uses 512 threads, 128
registers a thread and 94,208 bytes of shared memory (measured). Four preparation warps are slower (3.60 ms).

### D4. The input ring starts on a 128-byte boundary

`cp.async` fills a shared-memory ring two blocks ahead. With the ring 32 bytes off a 128-byte boundary the kernel took 4.11
to 4.16 ms; on it, 3.35 to 3.45 ms, three alternating rounds, nothing else changed (measured, `align.out`). A `static_assert`
on the ring's offset keeps it there. TMA copies were no faster (3.36 to 3.45 ms) and need a descriptor for each call.

### D5. The new convolution state goes through a tail

Decode keeps one convolution state per layer and updates it in place (code, `src/engine/binding.rs`). The three value heads
of a key head read the same q and k channels, and nothing guarantees that their CTAs run together, so writing in place could
feed a late CTA new values. The kernel writes a 61,440-byte tail, the first value head of each key head writing q and k, and
the call copies it over on the same stream. `ple_prefill_apply` uses the same scheme. The recurrent state needs no tail: each CTA
reads all of its own slab before it writes it.

### D6. Errors are measured against the head's largest value

Decode's check divides an output's error by that output plus 1% of the largest. The prototype reaches 6.4e-2 by that measure
over 16,384 tokens, above 1/64, and 1.11e-2 against the head's largest output at the token (measured, `tolerance.out`). The
block form's errors follow the head's large terms, so a small output beside a large one is further off relative to itself.

The chosen measure has room for a correct kernel: when `o` falls near a BF16 tie the two sides may take neighbours, 2^-7 of
the value, and rounding `y` adds 2^-8, together 1.17e-2 (arithmetic). With D2's 1.06e-3 that is 1.28e-2, against a limit of
1.56e-2. The measure is weaker than decode's for small outputs. Two kernels compared with each other get 1/32.
The state's worst error on random operands is 8.1e-4 of its head's largest value (measured, saved runs).

Two things in the test operands looked like kernel errors and were not (measured, `verify/diag-ties.out` and `verify/diag-equal-rows.out`):

- **Ties.** The reference convolves in f64 and the kernel in FP32. Near a BF16 tie they can round one element of q or k to
  different neighbours. On one nearly cancelled output in 131,072 that gave 9.2e-2; rounding the element the other way gave
  1.6e-3. The operands are moved off ties. With that, five seeds of 131,072 outputs stay at or below 1.14e-2.
- **Equal rows.** A state whose rows are all alike has 128 equal outputs. In 300 runs of the 2^80 case, each error above 1/64
  was at a cosine below 5e-5 between q and the state. The large value now sits in a different column in each row.

A largest error near 1.1e-2 comes from the BF16 outputs, so it cannot tell a TF32 operand from a BF16 one: five such
roundings stayed below 1/64. The root mean square over a head separates them, 2.03e-3 at most for the kernel over 8 seeds
against 2.3e-3 and up, or 2.9e-4 against 6.9e-4 and up for the state (measured). `verify` limits both.

### D7. Extremes: the same gate and norms, a floor on decays, and a stated limit

- **q and k.** The preparation warps scale a token's row by an exact 2^-e when an element reaches 2^57, as decode does. A
  warp vote finds such rows; computing the scale for every row cost 0.13 ms a layer (measured, `verify/guards.out`).
- **Gate.** Decode's exact form of `a + dt_bias` is shared, not copied. Each exponent is floored at -110 before the block's
  running sum: `e^-110` is 0 in FP32 either way, while an unbounded one would erase its neighbours' exponents.
- **Output norm.** The state warps add plain squares, and rescale only when a token's sum reaches 2^120. Every warp adds
  the same partial sums, so all of them reach the same decision without telling each other. Deciding with a reduction across
  the warps cost 0.12 ms a layer (measured, `verify/guards.out`).
- **Limit.** Two of decode's nine crafted cases are outside the block form: a 2^126 state, whose product with K overflows
  before the decay, and an update that cancels a 2^24 term beside a 2^-4 one. A state is a gated mix of SiLU outputs along unit
  keys, so neither is expected from a real prompt (unverified; SHA-1361's comparison of whole prompts would show it).

### D8. When the plan exists

Only value heads of 128 are planned, because 8 state warps of 16 rows and the shared-memory layout are tuned for them. A
note names the reason otherwise; no slower fallback is generated.

## Risks / Trade-offs

- **TF32 holds 11 significant bits of the state.** A query nearly orthogonal to every row of a head's state can cancel to less
  than the rounding. Decode keeps FP32 there. → Stated as a limit, not fixed: keeping FP32 would take the state product off the
  tensor cores. SHA-1361's comparison of whole prompts with decode shows whether real prompts reach it.
- **The built kernel may be slower than the prototype.** The convolution tail and D7 add work. → Time each addition with
  `--bench`. State warps are the slower side (measured, `ncu-timeline.out`), so new work goes to the preparation warps first.
- **Register pressure.** The prototype is at 128 registers a thread, and 512 threads at 128 fill an SM. → Check the count after
  each step; a spill or a higher count is a failure to fix, not to accept.
- **Verify operands are random, not captured from the model.** → SHA-1361 compares whole prompts with decode.
- **SHA-1360 and SHA-757 edit the same chunk plan.** → Both merged first and this change's branch holds them. No kernel is left
  missing, so the plan's total is now the one a prefill is admitted with: GDN's projection buffers count in it, as QSA's do.
