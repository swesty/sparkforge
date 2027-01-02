# Store the prompt chunk's streams once per layer

## Why

At 16,384 tokens the four HyperConnection streams take 336 MB, and each of Flash Next's 96 prefill mixers writes all of them to DRAM, although the next mixer is often
their only reader. In each layer the attention mixer's streams are read once more, by the layer's MoE mixer, which adds the attention output and writes them again.

Leaving out the attention mixer's write saves 0.58 ms per pair of mixers in a standalone prototype (medians of five processes 562 to 647 µs, faster in 107 of 120
alternating rounds; the same-against-same control is within 22 µs), with every output bit equal (measured: sparkforge-probes `SHA-1621-skip-stream-writes/skip-2.txt`).

## What Changes

- A layer's attention mixer no longer stores its combined streams if only the layer's MoE mixer reads them. The MoE mixer reads the streams that the attention mixer
  read, adds the output that was pending there, then the attention output, each rounded to BF16 as today, and stores the result.
- The up kernel of a mixer that stored nothing adds the pending block output itself.
- The chunk plan keeps the streams, block output and injections that the attention mixer read until the MoE mixer has run, and places its values by bytes times lifetime.
- `verify` holds a pair of mixers that stores once to the bits of one that stores twice, and times both.
- The exact kernels (`--hc-exact`, and the MTP layer's prompt blocks) store at every mixer, as do layers that a DFlash2 drafter taps.

**Expected effect:** about 28 ms less at 16,384 tokens (0.58 ms times 48 layers, arithmetic), about 1% of the 2.58 s cold time to the first token. Measured with
`verify --bench` in alternating pairs at 16,384 tokens, then with the cold time to the first token before and after.

## Non-goals

- Skipping across layers. The MoE output would have to be held through the next layer's attention, and each further mixer adds another block output to read.
- 8-bit mixer weights, decode's mixers, and any new rounding point.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-codegen`: two more forms of the one pass, one that stores no streams and one that adds two block outputs; the up kernels can add one.
- `kernel-planning`: the chunk plan says which mixers store no streams, and how long their inputs live.
- `gpu-verification`: a pair that stores once is compared with one that stores twice, bit for bit, and timed beside it.

## Impact

`src/codegen.rs`, `src/hc_prefill.rs`, `src/engine/prefill.rs`, `src/engine/chunk.rs`, `src/engine/arena.rs`, `src/engine/memory.rs`, `src/engine/block_drafter.rs`,
`src/verify/hc_prefill.rs`, the other callers of a mixer chunk, tests, documentation. Decode and the output bits do not change.
