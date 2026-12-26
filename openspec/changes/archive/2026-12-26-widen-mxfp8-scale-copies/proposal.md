# Proposal

## Why

Flash Next's MXFP8 prefill GEMMs copy each row's block scales 4 bytes at a time, one copy per row and a wait every 128
values of K. The scales are 3% of the operand bytes, but on spark-5 skipping only their loads raised SHA-776's prototype
from 65% to 74% of the FP8 peak on `gdn_in_proj` and from 60% to 72% on `gdn_out_proj`, at 4,096 tokens
(probes:SHA-776-mxfp8-prefill-gemm/proto/bounds-hw-1.txt). Copying 16 bytes a quarter as often took 8 to 12% less time
there, with correct output (`proto/sc16-1.txt`). The generated kernels gain less, about 2 to 7%: they compile N and K in,
which already made their 4-byte copies cheaper than the prototype's (probes:SHA-1352-mxfp8-scale-copies).

## What Changes

- The planner records `scale_bytes`, the bytes of a row's scales per copy: 16 when K is a multiple of 512, else 4.
- The GEMM's two scale buffers hold that many bytes a row, so the K = 2,560 and K = 6,144 GEMMs take 40,976 bytes of
  shared memory in place of 34,832, still two blocks per SM.
- **BREAKING** (no caller but `verify` yet): the host call requires both sides' scales aligned to `scale_bytes`, 16 in place
  of 4 on those shapes. The loader gives each checkpoint scale tensor its own allocation, so loaded weights qualify.

## Non-goals

- Reaching 80% of peak, or a faster `shared_down` (K = 640: 20 scale bytes a row, not whole 16-byte copies).
- A Flash Next prefill that calls the kernels, and any change to what they compute.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`: the MXFP8 prefill plan carries `scale_bytes`, and its shared memory follows from it.
- `kernel-codegen`: the host call's alignment rule names the scales' copy size.
- `gpu-verification`: misaligned scales are refused on both sides, at an offset 4-byte copies would accept.

## Impact

- `src/plan.rs`, `src/codegen.rs`, `src/prefill.rs`, `src/verify.rs`; `tests/mx8_gemm.rs` and the pinned Flash Next source
  digest in `tests/bf12_storage.rs` and `tests/verify_rows.rs`.
- `knowledge/playbooks/prefill-gemm.md`.
