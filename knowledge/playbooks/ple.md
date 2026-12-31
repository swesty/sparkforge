<!--
SPDX-License-Identifier: Apache-2.0
Author: swesty
-->

# Playbook: token embedding and PLE n-gram stage

Last checked: 2026-12-31 (sparkforge `bdba660`, Linear SHA-1458; published work searched from 2025-01-01 to 2026-12-31).
Labels and source names are defined in [../README.md](../README.md); hardware numbers are in [../gb10.md](../gb10.md).

**Scope:** the first two stages of a Flash Next pass, at one token (decode) and over a prompt chunk (prefill). The
embedding copies a 2,560-wide table row into four residual streams. The PLE stage, once at layer 1, decodes 16 packed
n-gram rows into 2,560 values; projects them to a key (10,240) and a value (2,560); gates the value once per stream;
normalizes it; runs a causal convolution of 4 taps 3 tokens apart; and adds the result to the streams (code:
`src/ple.rs`). Reading the rows from disk is not covered here, except that a
cold 16,384-token prompt of real text spent 216 to 222 ms on it, of 3.21 s to the first token (measured, spark-5, 2026-12-28,
probes:runs/2026-12-28-SHA-1361-ckpt-16k-prose-4 to -6). The projections are the BF16 GEMV of
[gemv-m1.md](gemv-m1.md) at one token and the BF16 GEMM of [prefill-gemm.md](prefill-gemm.md) over a chunk.

## The limit

For 16,384 tokens, with S = 335.5 MB for four streams and H = 83.9 MB for one (all arithmetic, unverified):

| part | bound | floor |
|---|---|---|
| embedding | memory, S + H | 1.6 ms |
| row decode | memory, 0.11 GB | 0.4 ms |
| key and value projections | compute, 1,074 GFLOP at the 124.5 TFLOPS BF16 peak | 8.6 ms |
| gate, normalize, convolve, add | memory, 3S + 2H (residual, key and output; block output and value) | 4.5 ms |

Memory floors use 262.6 GB/s. The convolution is what makes the last row a design question: token t needs the
normalized rows of t-3, t-6 and t-9, so a kernel that writes them out and reads them back pays for extra traffic.

## Current best on GB10

| kernel, 16,384 tokens | time | against its floor | How known |
|---|---|---|---|
| `embed_prefill` | 1,902–1,904 µs | 220 GB/s, 84% of 262.6 | measured |
| `ple_prefill_gather` | 455–463 µs | 233 GB/s, 89% of 262.6 | measured |
| `gemm_ple_key_proj` (N 10,240, K 2,560) | 11.48–11.49 ms | 75 TFLOPS, 60% of peak | measured |
| `gemm_ple_value_proj` (N 2,560, K 2,560) | 2,868–2,892 µs | 75 TFLOPS, 60% of peak | measured |
| `ple_prefill_apply` | 5,348–5,372 µs | 219 GB/s, 84% of 262.6 | measured |
| `ple_prefill_commit` (history ring) | 4.5–5.1 µs | – | measured |
| **PLE stage, five launches** | **19.87–20.07 ms** | – | measured |
| `ple_prefill_rows` (rows from the resident table, SHA-1458) | 144.1 µs | synthetic 0.7 MB table in L2; not a DRAM figure | measured |

Source: probes:runs/2026-12-27-SHA-1364-input-prefill-wide-filter-r1 to -r3 (spark-5, driver 580.178.04, CUDA 13.0,
beside the idle vLLM lane; each time is a median after an L2 eviction, and the range covers the three runs). Operands
are random, not captured from the model. The chunk runner calls these kernels for every `generate` prompt (SHA-1361).

**Against vLLM:** its PLE stage took 31.9 ms for 15,360 tokens, and the stream combine before it, which
`ple_prefill_apply` does itself, 3.4 ms: 37.7 ms scaled to 16,384 tokens (measured in the lab's trace
`E-prefill-16k-current`; the scaling is arithmetic). Its time is in a full prefill and ours is isolated.

`ple_prefill_rows`: probes:runs/2026-12-31-SHA-1458-verify-bench (spark-5, `7d9d957`, CUDA 13.0, the lane stopped). Its
table is small enough to stay in L2, so the real table's scattered DRAM reads will be slower (unverified by how much).

At one token, `gemv_ple_key_proj` takes 210.7 µs and `gemv_ple_value_proj` 55.5 µs (measured:
[../bench-timing.md](../bench-timing.md)).

## What the measurements say

- **The projections are about 72% of the stage.** They run at the BF16 template's usual 75 TFLOPS, 60% of peak. vLLM's
  merged key and value GEMM reached 88.5 TFLOPS at 15,360 tokens (arithmetic from its measured 11.37 ms), so a faster
  BF16 GEMM is worth more here than any further work on the other kernels.
- **One kernel beats two.** Every split writes an intermediate result to DRAM and reads it back.
- **Load width matters.** The filter's 32 values per thread are contiguous. Reading them as thirty-two 2-byte loads
  instead of four 16-byte loads cost 0.46 ms of `ple_prefill_apply` (5.82 against 5.36 ms, measured:
  probes:runs/2026-12-27-SHA-1364-input-prefill-r1, -r2 against the runs above).
- **The resident table takes the PLE read out of the time to first token.** A cold 16,384-token prose prompt took 2,605
  and 2,685 ms with `--ple resident` against 2,811 to 2,815 ms with the 216 to 218 ms host read (measured:
  probes:runs/2026-12-31-SHA-1458-prose-resident-2, -3 and prose-disk-1 to -3, `7d9d957`, spark-5, page cache dropped,
  `gpu_shared: no`, `cpu_shared: no`). The cost is 26.8 GiB of GPU memory, 14.9 to 15.7 GiB left free after the
  prompt chunk's memory against 42.6 to 42.7 on disk, and about 25 s more load. The 80 ms between the two resident runs
  is unexplained.
- **Overlapping the disk read with the GPU is closed, not built (SHA-1458).** With the table on disk, a one-chunk prompt
  reads every row before its first kernel. Only the PLE stage, before layer 1, needs them, so an overlap could hide the
  embedding and layer 0: about 61 ms if layer 0 takes the average of the 2,909 ms of kernels over 48 layers in the
  `f0842da` trace (unverified inference), against a 216 to 218 ms read. Chunks after the first already read beside the
  GPU. The resident table removes the whole read for anyone with 27 GiB to spare; vLLM's distinct-id `preadv` reads
  (below) remain the way to shorten the disk read itself.
- **The largest errors are BF16 ties, not chunking.** The gate is rounded to BF16 after a rounded dot product and
  score. Near a tie, a different summation order picks the neighbouring gate and moves a stream's whole row. Over
  262,144 token-streams, the chunk kernel landed a step away from the f64 reference 92 times and the decode kernel 93
  times (measured: probes:SHA-1364-ple-prefill/gate_ties.txt, 2 seeds, positions 0 and 14). The worst errors there were
  1.28e-2 and 1.14e-2 of `verify`'s 1.56e-2, decode's within 3% of them in every case. An earlier run on other random
  operands, not saved, reached 1.49e-2 in both kernels. The tolerance is not a proven bound, so if a new seed fails
  this row, first check whether the decode kernel misses on the same token.

## Tried, and what happened

Prototypes, 16,384 tokens, median of 7 with L2 evicted (measured: probes:SHA-1364-ple-prefill/run-1.txt).

| design | time | floor | result |
|---|---|---|---|
| Write gated rows and a norm factor, then convolve (TensorFold's split) | 5.07 + 4.63 = 9.70 ms | 8.6 ms | rejected |
| Write only the gate and norm factor; the convolution rebuilds each value | 3.45 + 3.83 = 7.28 ms | 6.4 ms | rejected |
| One kernel; a block walks every third token of one stream and keeps the three earlier normalized values in registers | 5.15 ms | 4.5 ms | **chosen** |
| The same with the norm weights and filter also held in registers | 6.85 ms | 4.5 ms | rejected: 133 registers a thread instead of 95 |

Why more registers cost time is unverified; fewer resident blocks per SM is the likely cause and was not profiled. 288
and 576 blocks were equally fast (5.16 and 5.15 ms); 48 blocks took 7.21 ms.

## Published, not yet tried on GB10

Searched 2026-12-27 for PLE, n-gram embedding and causal convolution kernels on sm_120 and sm_121. No published kernel
does this stage in one pass.

| technique | source, license, date | reported result | what it would test here |
|---|---|---|---|
| Gate, convolution and ring write-back as separate Triton kernels, with a merged key and value GEMM | vLLM `qwen4_exp` (`ple.py`, `ple_layer.py`), Apache-2.0, main `15ed2a49b`, read 2026-12-27 | none stated; timed in the lab's trace, above | Merging key and value into one N = 12,800 GEMM: one launch and one read of the decoded rows |
| Batched convolution over lanes that recomputes each tap's norm from gated rows | TensorFold `flashnext_ple_lanes.cuh`, Apache-2.0, main `4f7ed413b`, read 2026-12-27 | none stated | Tried: the first split above |
| Host row reads for an offloaded table: distinct ids only (`unique`), `posix_fadvise(WILLNEED)` on every page run, then one `preadv` per row; the pinned lookup starts while the previous decoder layer runs | vLLM `qwen4_exp` (`nvidia/ngram_embedding.py`, `common/ngram_embedding.py`), Apache-2.0, last changed `b11d81e1eb` 2026-12-01, read 2026-12-31 | none stated | Whether deduplicating repeated n-grams and advising the whole read first shortens the 216–222 ms cold read in disk mode |
| Depthwise causal Conv1d, BF16, kernel width 2 to 256 | cuDNN [`CausalConv1d`](https://docs.nvidia.com/cudnn/operations/CausalConv1d.md), undated, read 2026-12-27; the page states no license | none stated. Its one-token update op lists 12.1 as compile-validated only | Little: no dilation is documented, and a separate convolution needs the normalized rows in DRAM |

## Open questions

- **Can the BF16 prefill GEMM go faster on these shapes?** At vLLM's 88.5 TFLOPS the projections would take
  12.1 ms instead of 14.4 (arithmetic). Decision experiment: time cuBLAS on N = 12,800, K = 2,560, M = 16,384 beside
  `verify --bench`'s two rows. No lane stop needed.
- **Does the stage keep its isolated time in a real prefill?** The keys and values are written just before
  `ple_prefill_apply` reads them, but at 420 MB they cannot stay in L2 (inference). Decision experiment: a node-level
  trace of the first batched Flash Next prefill (SHA-1361), which stops the spark-5 lane; ask first.

- **How long does `ple_prefill_rows` take on the real table?** Its `verify` row (144 µs) reads a synthetic table that
  stays in L2; the 28.8 GB table's rows come from DRAM, scattered. Floor at 16,384 tokens: about 64 MB of sectors,
  0.24 ms at 262.6 GB/s (unverified arithmetic). It cannot be much more, since the resident runs saved 128 to 208 ms of a
  216 to 218 ms read. Decision experiment: an nsys trace of `generate --ple resident` on the prose prompt, which stops the
  spark-5 lane; ask first.

## Measuring on GB10

1. `cargo run --release --features cuda -- verify configs/qwen3.8-flash-next-nvfp4.json --prefill-tokens 16384 --bench`
   runs beside the lane. It checks each kernel at 1, 8, 9, 10, 100 and 16,384 tokens, a split chunk against a whole
   one, and both against the decode kernels, then times each kernel and the stage.
2. probes:SHA-1364-ple-prefill/mutate.py breaks the kernels in 14 ways; each must fail `verify`
   (`mutants.txt`). Rerun it after changing the checks.
3. Save runs with `tools/save-run.sh <ticket> <label> -- verify <config> --bench` and cite the run directory.
