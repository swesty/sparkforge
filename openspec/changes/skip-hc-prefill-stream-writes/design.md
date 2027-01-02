# Design

## Context

See proposal.md for why. What the design rests on:

- **Code:** a layer runs attention mixer, attention (GDN or QSA), MoE mixer, MoE. In plain generation nothing but the MoE mixer reads the attention mixer's streams.
  A DFlash2 drafter reads them at the layers it taps.
- **Measured** (`SHA-1621-skip-stream-writes/skip-2.txt`; spark-5, 16,384 tokens, five processes of 24 alternating rounds): 562, 572, 580, 592 and 647 µs saved a pair.
- **Arithmetic:** a pair moves 336 MB less to DRAM and reads one more block output (84 MB) in the up kernel and one in the MoE mixer.

## Goals / Non-Goals

**Goals:** the prototype's gain in the engine, with the bits of today's prefill. **Non-Goals:** see proposal.md.

## Decisions

**D1. Null pointers at launch, not more compiled kernels.** A null `state_out` stores nothing, a null `held_block` adds nothing, and the up kernels take a nullable
block output. *Alternative:* a compiled form per case, as the prototype timed. The registers and the paired timing decide (task 4.2): if the pointers cost the gain,
compile the forms.

**D2. The MoE mixer adds the two outputs in today's order, rounding after each.** One sum with a single rounding would be cheaper and would change bits.

**D3. Skip within a layer only.** The attention mixer's inputs then live across one attention stage. The live peak stays where it is, in the PLE stage.

**D4. The chunk plan decides from who reads the streams.** A mixer holds when its streams are tiled, which already means that only mixers read them, and their last reader
is the layer's MoE mixer. `ChunkPlan::keep_rows`, which names a drafter's taps, also makes those mixers store again.

**D5. Values are placed by bytes times lifetime.** The longer lifetimes made the former order, largest first, leave gaps: 1,569 MB for 1,269 MB live at 16,384 tokens, against
1,396 MB before this change. Bytes times lifetime gives 1,400 MB.

## Risks / Trade-offs

- [The prototype's gain may not carry over to the engine] → alternating pairs of `verify --bench` against `main` first, then the cold time to the first token. If the pairs
  do not improve, the change is not merged and the playbook records by how much it missed.
- [A value that the MoE mixer still needs is overwritten] → a host test replays the chunk's reads and writes against the arena, and the small-checkpoint chunk tests compare a
  chunk's state bits with those of `main`.
- [With a drafter the gain is smaller] → each tapped layer keeps today's cost; nothing gets slower.
