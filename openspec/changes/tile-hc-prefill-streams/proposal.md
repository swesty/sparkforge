# Tile the prompt chunk's streams between mixers

## Why

Flash Next's 96 prefill mixers wait for memory, not for arithmetic. At 16,384 tokens `hc_prefill_combine_down` takes 4.87 ms and reads 493 MB from DRAM at 101 GB/s
(measured: sparkforge-probes `SHA-1597-hc-prefill-ncu`). Skipping its matrix products saves nothing; skipping its weight loads saves 0.7 ms. Each step of a block
reads 64 bytes from each of 128 stream rows and 324 weight rows that lie 20 KB apart.

Storing both in the order the kernels read them saves 1.12 ms per pair of mixers in a standalone prototype, faster in 21 of 21 rounds, with every output bit equal
(measured: sparkforge-probes `SHA-1597-hc-tiled-streams/all-2.txt`).

## What Changes

- Streams that only mixers read are stored in tiles: `[token / 128][stream][column / 32][token % 128][column % 32]`. Streams that anything else reads keep their rows.
- The one-pass kernel reads the down and injection weights from a scratch copy in the order of its steps. With 12-bit storage `hc_prefill_unpack` writes that order
  directly; with BF16 storage a new kernel, `hc_prefill_repack`, makes the copy.
- `verify` holds the tiled mixer to the row mixer's bits, and times both.
- The exact kernels (`--hc-exact`, and the MTP layer's prompt blocks) keep rows for streams and weights.

**Expected effect:** about 54 ms less at 16,384 tokens (1.12 ms times 48 pairs, arithmetic), about 2% of the 2.63 s cold time to the first token. Measured with
`verify --bench` in alternating pairs at 4,096 and 16,384 tokens, then with the cold time to the first token before and after.

## Non-goals

- Storing the streams only at every second mixer (a further 0.7 ms a pair in the prototype). It builds on this change and is separate work.
- 8-bit mixer weights, decode's mixers, and any new rounding point.
- Tiling the up weights, which gained nothing that could be measured.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-codegen`: the one-pass and up kernels take either stream layout; the one pass reads weights in step order.
- `kernel-planning`: the chunk plan says which streams are tiled, and counts the weight copy in both storages.
- `gpu-verification`: tiled mixers are compared with row mixers bit for bit, and timed beside them.

## Impact

`src/codegen.rs`, `src/plan.rs`, `src/hc_prefill.rs`, `src/engine/prefill.rs`, `src/engine/chunk.rs`, `src/engine/block_drafter.rs`, `src/gaps.rs`,
`src/verify/hc_prefill.rs`, the block round's callers, tests, documentation. Decode, its weights in GPU memory and the output bits do not change.
