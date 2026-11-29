## 1. Kernels

- [x] 1.1 Shared gate/up epilogue: SiLU·up in f64 from the f64 sums, never narrowed.
- [x] 1.2 Down combine: one f64 fma of the gate, the f64 shared row and the routed sum, rounded once to BF16; a zero gate writes the routed sum without reading the shared row.

## 2. Planning

- [x] 2.1 MoE layer shared-memory needs in u64, with a host test for top-k 32 and width 2^26.

## 3. Verification

- [x] 3.1 Sentinels before the routed-only launch, every output required to be overwritten.
- [x] 3.2 One-expert tail fixtures: the existing tails, shared silu 2^-61 and 2^-71, residuals 2^-26 and 2^-25, and a zero gate over an infinite shared row.
- [x] 3.3 GB10: `verify --bench` passes, F9 timed against main, and the epilogue, combine and zero-gate mutations fail.
