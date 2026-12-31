# Proposal

## Why

With `generate --mtp`, the first token comes far too late. After the target has taken in the prompt, the MTP layer (the
checkpoint's drafting layer) runs over every prompt position, 8 at a time, and that takes longer than the prompt itself:
4,522.7 ms of a 7,527.7 ms time to first token at 16K, and 1,120.0 of 2,125.6 ms at 4K (measured, spark-5, sparkforge
`410a89b`).

Most of that work is thrown away. The first round starts from the *target's* streams at the last prompt position, so
nothing reads the MTP layer's output at a prompt position. Only its four caches matter: keys, values, the raw index keys
and the compressed index keys.

## What Changes

- The MTP prefill stops after its last cache write. It no longer selects groups, attends, or runs the second mixer, the
  MoE layer and the final mixer.
- After a prompt that went in as chunks, it runs over blocks of up to 2,048 positions. Two new BF16 GEMMs do its matrix
  products: `gemm_mtp_fc` for both input projections and `gemm_mtp_qsa_in_proj` for the attention input. The target's
  prompt kernels do the rest on the MTP layer's weights and caches.
- `--token-by-token` keeps the groups of 8, now cut after the cache writes. Its results stay bit for bit what one
  position at a time gives. A plan without the two GEMMs also uses the groups, and a plan note says why.

## Expected effect on GB10

The target is an MTP prefill of at most 10% of the prompt's own prefill time at 4K and 16K. The three products are about
2.1 TFLOP at 16K, 17 ms at GB10's 124.5 TFLOP/s BF16 peak (arithmetic, not measured), against about 300 ms allowed.
`generate --mtp 4` on 4K and 16K prompts measures it, on spark-5 with nothing else on the GPU or CPU.

## Non-goals

- The round itself, the drafts and the verify pass.
- A prefill for the MTP layer's MoE experts: nothing needs their output at a prompt position.
- Sharing one pass between the target's chunks and the MTP layer.
