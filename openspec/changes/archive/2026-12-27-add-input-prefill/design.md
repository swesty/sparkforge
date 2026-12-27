# Design: prefill kernels for Flash Next's token embedding and PLE stage

Labels: **measured** on spark-5 (GB10, driver 580.178.04), **code** in this repository, **arithmetic**, **unverified**.

## Context

The PLE stage decodes 1,440 bytes per token into 2,560 values, projects them to a key (10,240) and a value (2,560),
gates the value once per stream, normalizes it, runs a causal convolution with 4 taps 3 tokens apart, and adds the
result to the four streams (code, `src/ple.rs`). Token t therefore needs the normalized rows of t-3, t-6 and t-9.

## Decisions

### D1. One kernel applies the stage, walking tokens three apart

A block owns one stream and one residue of the token index modulo 3 and walks a run of those tokens in order. The taps
are three tokens apart, so a thread keeps the three earlier normalized values of its 8 channels in registers. A run
first recomputes the three tokens before it, or reads them from the history ring when they precede the chunk.

| design, 16,384 tokens | time (measured, prototype) | floor at 262.6 GB/s (arithmetic) |
|---|---|---|
| Write gated rows, then convolve (TensorFold's split) | 9.70 ms | 8.6 ms |
| Write only the gate and norm factor, rebuild the rest | 7.28 ms | 6.4 ms |
| One kernel (chosen) | 5.15 ms | 4.5 ms |

Source: probes:SHA-1364-ple-prefill/. Keeping the norm weights and filter in registers took 6.85 ms, with 133 registers
a thread instead of 95, so they are read again for every token.

### D2. The output is not the input buffer

A run recomputes tokens that another block finishes, so it reads their residual rows. Writing in place would race. The
host call refuses an output that overlaps any input.

### D3. New ring rows go through a scratch buffer

The chunk's first tokens read the ring, so the apply kernel writes its last 9 normalized rows to `tail`, at their ring
slots, and `ple_prefill_commit` copies them. A chunk shorter than 9 tokens leaves the older rows it did not reach.

### D4. Decode's rounding points are kept

Every BF16 rounding of `ple_conv_norm_apply` is repeated, and the convolution adds its taps in decode's order. The two
kernels still add the dot product and the norms over different thread layouts, so when the dot product, score or gate
falls near a BF16 tie they can take different neighbours, which moves one stream's whole row by a gate step.

Measured over 262,144 token-streams (2 seeds, 2 starts; probes:SHA-1364-ple-prefill/gate_ties.txt): the chunk kernel
differs from the f64 reference by a gate step in 92 and the decode kernel in 93. The largest error there was 1.28e-2 of
a 1.56e-2 tolerance; an earlier run on other operands, not saved, reached 1.49e-2 in both kernels. The tolerance is
therefore not a bound: a seed could exceed it with a correct kernel.

### D5. Projections reuse the BF16 prefill GEMM

Only a tile whose BN divides N is planned. The two tiles belong to `input_prefill`, not to the dense GEMM list.

## Risks

- The operands in `verify` are random, not captured from the model.
- The projections take most of the stage, at the BF16 template's known rate, which is below cuBLAS's (PR #27).
