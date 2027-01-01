# Design

## Context

See proposal.md for why. What the design rests on:

- **Code:** a chunk's streams are read by the next mixer, except in four places: the PLE stage (Flash Next has one, near the start), the final mixer and the MTP
  prefill (the last MoE mixer's output), and DFlash2's taps (`tap_chunk`, one attention mixer per tapped layer). The embedding and the PLE stage write rows.
- **Code:** `generate` stores the down weights in 12 bits by default, and `hc_prefill_unpack` rebuilds one mixer's 6.6 MB just before the mixer.
- **Measured** (`SHA-1597-hc-tiled-streams/all-2.txt`; spark-5, 16,384 tokens, cold L2, both sides rewriting the weights before each mixer):

  | change | saved per pair of mixers | faster in |
  |---|---:|---:|
  | weights in step order | 0.27 ms | 14 of 21 |
  | tiled streams | 0.58 ms | 18 of 21 |
  | both | 1.12 ms | 21 of 21 |
  | both, with the 256-byte prefetch runs that suit rows | 0.63 ms | 21 of 21 |

- **Unverified:** why scattered 64-byte reads cost this much (address translation or half-used 128-byte L2 lines). The design does not depend on which.

## Goals / Non-Goals

**Goals:** the prototype's gain in the engine, with the bits of today's prefill. **Non-Goals:** see proposal.md.

## Decisions

**D1. A flag per buffer at launch, not two copies of each kernel.** In both layouts a token tile starts at the same byte, and a stream, a step and a token are fixed
strides from there. The kernels take `state_tiled` and `out_tiled` and pick the strides once. *Alternative:* a compiled form per combination, which is what the
prototype timed. That is up to four forms of `combine_down` and two of each `up`. Task 4.2 compares the mixer with the prototype; if the flags cost more than
0.1 ms a mixer, compile the tiled form separately.

**D2. Mixers next to a row reader write or read rows; nothing converts.** About 5 of 96 mixers touch a row buffer in plain generation and up to 10 with DFlash2's five
taps. They lose part of the gain. *Alternative:* teach the PLE stage, the final mixer, the MTP prefill and the taps to read tiles, which changes four more kernel
families for about 5% of the gain.

**D3. The chunk plan decides the layout from who reads a buffer.** A mixer's output is tiled when the plan has the one pass and every stage that binds it is a
mixer. A drafter's taps are not stages of the target, so whoever plans chunks for a drafter names them (`ChunkPlan::keep_rows`), and a tap on a tiled buffer is refused.

**D4. Tiled buffers hold whole token tiles.** A chunk of 100 tokens uses 128 rows of room. At 16,384 tokens nothing grows. The rows past the chunk are not written.

**D5. Weights in step order live in one mixer's scratch.** The layout is `[stream][step][324 rows][32]`, the size of today's rebuilt rows. *Alternative:* keep a second copy of
all mixers' down weights in this order, which costs about 640 MB and saves only the 30 µs copy. Decode reads the same matrices by row, so they cannot simply be reordered.

**D6. The prefetch run follows the input's layout:** 128 bytes a row for tiles, the shipped 256 for rows.

## Risks / Trade-offs

- [The prototype's gain may not carry over to the engine] → `verify --bench` in alternating pairs before the engine is timed, and the cold time to the first token before
  the change is adopted. If the median pair does not improve, the change is not merged and the playbook records by how much it missed.
- [A reader of rows is missed and reads tiles] → D3 derives the layout from the bindings, and the small-checkpoint chunk tests compare a chunk with decode.
- [SHA-1545 also edits `src/engine/block_drafter.rs`] → the change there is one refusal; merge whichever lands second.
