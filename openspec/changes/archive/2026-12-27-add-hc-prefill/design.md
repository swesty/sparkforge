# Design: prefill kernels for Flash Next's HyperConnection mixers

Labels: **measured** on spark-5 (GB10, driver 580.178.04, CUDA 13.0), **code** in this repository, **arithmetic**,
**unverified**. Prototype times are cold-L2 medians of 7 at 16,384 tokens, from probes:SHA-1360-hc-prefill/.

## Context

A mixer adds the pending block output to 4 streams of 2,560 values, normalizes each stream, projects the 10,240 values
to 320 (plus 4 injection values for the next mixer), projects 320 back to 10,240 gates, and averages the gated streams
(code, `src/hc.rs`). One chunk's streams are 336 MB, 14 times L2, so every pass over them comes from DRAM.

## Decisions

### D1. Three kernels: combine and norm factor, down, up

`hc_prefill_combine` writes the combined streams and one f32 norm factor per stream. `hc_prefill_down` and
`hc_prefill_up` rebuild the normalized values from those two, so the normalized streams are never written.

| design | whole mixer (measured, prototype) | floor at 262.6 GB/s (arithmetic) |
|---|---:|---:|
| Combine, down, up (chosen) | 8.67 ms | 5.80 ms |
| Combine inside down, scaling each stream's sum by its factor at the end | 7.06 ms | 4.52 ms |
| Combine inside down, reading the rows twice | 9.57 ms | not computed |

The second row is faster but applies the factor after the BF16 rounding of the normalized value, where the model and
decode apply it before. SHA-1360 requires decode's arithmetic, so it is not used. Over 96 mixers it would save about
0.15 s.

### D2. A down block owns 128 tokens of one stream

The four blocks of a token tile each write f32 partial sums, and the last one to finish adds them in stream order. The
result therefore does not depend on which block is last. The arrival counter wraps to 0 after four arrivals, so it needs
no reset, and lives in the module.

### D3. Rows are prefetched, and that is what limits the rate

Skipping the matrix products changes nothing, while serving the streams from L2 cuts the time by a third or more
(measured), so the kernels wait for DRAM. Down asks for a row 6 steps ahead. In up, one block of 8 asks for the
whole 512-byte run of each row. Smaller token tiles, meant to keep the streams in L2 between kernels, were not faster.

### D4. 12-bit down weights are unpacked once per mixer

With `--bf16-storage bf12` the down weights exist only in 12 bits. `hc_prefill_unpack` rebuilds one mixer's 6.6 MB of
BF16 weights into a buffer that all mixers share. Keeping BF16 copies of all mixers would cost 0.64 GB (arithmetic).
The unpack takes 28 µs per mixer, 2.7 ms over 96 mixers (measured, `verify --bench`).

### D5. The chunk stores the low-rank rows and the injection apart

Decode writes both in one row of 324 values. A chunk writes `[tokens][320]` rows, already activated and 16-byte aligned,
and then `[tokens][4]` injection values, in the same number of bytes. `ChunkPlan::injection` gives the second range.

## Risks

- The operands in `verify` are random, not captured from the model.
- At 16,384 tokens the largest down difference from the f64 reference is 1.14e-2, against a tolerance of 1.56e-2
  (measured). The likely cause is one BF16 rounding of the low-rank value landing on the other side of a tie before the
  activation, which can move the result by about 1.4e-2 (arithmetic, not traced to the row).
- A device fault during a down launch leaves a counter mid-count. The CUDA context is unusable after a fault, so the
  module is loaded again before the next launch.
