## Why

Codex review of PRs #155 and #156 (the grouped NVFP4 prefill GEMMs, SHA-759) left six P2 findings, tracked in SHA-1316. Each needs malformed input or a false caller to trigger, so none changes a speed, but four of them let a check pass or spend minutes on input it should refuse at once:

- A layer check accepted S0E5M3 scale bytes 0xbf to 0xff as normal. The kernels convert a scale by subtracting 0x40, which turns 0xbf into 0x7f, E4M3's NaN.
- The `gate_up` value check gave a block of scale byte 0 the code ranges of a scaled block: [0, inf) for code 7, so a wrong value passed, and [0, 0] for code 0, so a correctly underflowed block failed.
- A route file that gives one token the same expert twice was refused only when its chunk was replayed, after about 2.8 GB of random experts were built and packed; a non-finite routing weight likewise.
- The bench's copy count assumed a launch reads its experts in the same order every time. Blocks of one launch have no fixed order, so a launch can read an expert last and the next launch on the same copy read it first, from L2.
- The spec did not say how a route file shorter than 4,096 tokens or longer than 16,384 makes its chunks.

The sixth finding, a launchable layer built from a caller's false sizes and reads, was fixed by SHA-777 (`ee43c07`) and SHA-1333 (`c8028fe`): a device launch refuses a layer that did not read its own buffers, and rechecks their sizes.

## What Changes

- `s0e5m3_is_normal` accepts only 0x48..=0xbe.
- A `gate_up` block of scale byte 0 must hold zero codes, and its references must be values whose block the quantizer rounds to scale 0.
- `verify` refuses a route file with a repeated expert in a token or a non-finite weight when it parses the file, before any expert weights are generated, in both the grouped and the MoE-layer checks.
- The grouped benches rotate over enough expert-table copies that every byte a launch reads was last read at least 3 x L2 bytes earlier, for any order of a launch's blocks. `gate_up`, one launch a step, now always rotates at least 2 copies.
- The spec states one rule for every chunk: a T-token chunk is the file's first T tokens, its first tokens repeated after its last until there are T.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `gpu-verification`: route-file refusals and chunk lengths, the scale-0 rule of the `gate_up` check, and the bench's copy count.
- `kernel-codegen`: the host launch refuses S0E5M3 bytes above the normal range.

## Impact

- `src/repack.rs`, `src/moe_prefill.rs`, `src/plan.rs`, `src/verify/moe_prefill.rs`, `src/verify/moe_layer_prefill.rs`, `tests/moe_prefill.rs`.
- No kernel source changes. The grouped benches may allocate one more copy of the expert table (about 1.4 GB for Flash Next at 16K), and their times may change slightly.
