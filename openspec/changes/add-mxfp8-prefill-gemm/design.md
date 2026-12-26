# Design: MXFP8 prefill GEMMs

Prototype measurements are from spark-5 (GB10, driver 580.178.04, CUDA 13.0, 2026-12-26, vLLM lane resident and idle),
in sparkforge-probes `SHA-776-mxfp8-prefill-gemm/proto`. FP8 peak: 249 TFLOPS.

## Decisions

**D1. Scale in the tensor core.** `mma.sync` takes UE8M0 block scales for E4M3 operands
(`kind::mxf8f6f4.block_scale.scale_vec::1X`). Scaling in software needs the product of each 32-block added separately,
and that alone capped the kernel near 60% of peak. The instruction's form is from FlashInfer's b12x (Apache-2.0).

**D2. TMA box copies.** With everything else removed, 16-byte `cp.async` loads ran at 41 to 52% of peak. One
`cp.async.bulk.tensor.2d` per operand and step is faster. Its out-of-bounds rows arrive as zeros, which covers a ragged
M and an N no tile divides (16,480 = 128.75 x 128), so N needs no padding. TMA needs a descriptor per operand, which the
host builds from the checked pointer and passes by value.

**D3. One tile, 128 x 128 x 64, two stages, two blocks per SM.** 34,832 B of shared memory and 8 warps of 64 x 32. Of the
tiles tried it was fastest or within run-to-run spread on all six shapes. 24 to 32 warps with smaller tiles spilled registers and
ran at 8 to 35% of peak.

**D4. Walk N inside an L2 group.** `group_n` is the most N tiles whose weights, plus one wave's A tiles, fit half of L2.
Half, not all: the other block on each SM and the output's writes use the cache too.

**D5. Epilogue through shared memory.** An `mma` lane holds two neighbouring columns, so storing from registers writes
4 bytes at a time. Transposing the tile through the shared memory the operands no longer need makes every store 16 bytes.

**D6. The quantizer's scale** is the smallest power of two, at least 2^-126, that brings the block within E4M3's 448; an
all-zero block gets 1, and subnormal inputs count as 0. It is a separate kernel, because one quantized activation feeds
several GEMMs. Its time is a DRAM floor: 16,384 x 2,560 values move 127 MB.

## Risks

- **`shared_down` misses 60%.** At 16,384 tokens it moves 96 MB for 53.7 GFLOP, at least 367 us at 262.6 GB/s, so no
  kernel of this shape that writes BF16 can pass 59% (arithmetic).
- **cuDNN is still faster on some shapes at M = 4,096.** FlashInfer 0.7.7's cuDNN reads 732 us on 2,560 x 6,144 and
  165.5 us on 1,280 x 2,560 (measured earlier on this GB10).
- **Numerics are this quantizer's,** not a captured vLLM activation's; no Flash Next prefill calls the kernels yet, so
  no logprobs are checked.
