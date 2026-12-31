# Read step data as ordinary memory in kernels that wait

## Why

A kernel launched under PDL can be resident while an earlier kernel of the step is still writing its input. If it reads
that input as constant memory (`ld.global.nc`), it promises that the data does not change while it runs. That promise is
false, and `gemv_mtp_hc_up_m8` read wrong values this way in 3 of 3 runs although every load came after the wait (spark-5,
sparkforge-probes `SHA-1433-mtp-prefill/logs/up-pdl-matrix-2.log`). Today the spec forbids it only for the width-M
HyperConnection down and a few newer kernels. At `dcf30e1`, 88 parameters of waiting kernels were still declared
`const T* __restrict__`; most of them hold step data. The MoE kernels and the sparse attention also read step data with
`__ldg`, which is constant memory whatever the declaration says.

## What Changes

- A new requirement covers every waiting kernel: step data is neither declared `const T* __restrict__` nor read with `__ldg`.
- The templates of the waiting kernels follow it. Weights, and tables written before the graph is launched, keep both.
- `tests/pdl_inputs.rs` checks it on the bound launch lists.

No output changes are expected, and no speed gain. The target was no loss in `verify --bench` or in decode. Measured: the MoE
layer may cost about 1.8 µs more when chained, and the 4K decode step read 0.17% slower on average, within noise.

## Non-goals

- Checking the compiled code for loads moved above the wait.
- Which kernels wait, and kernels that do not wait (prefill chunks).

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-codegen`: one added requirement, and the drafter's requirement no longer says that the target's shared templates
  stay unchanged (the target's GEMVs now take the plain input the drafter needed).

## Impact

`src/codegen.rs`, `src/drafter/codegen.rs`, the pinned source digests in three tests, and the new test.
