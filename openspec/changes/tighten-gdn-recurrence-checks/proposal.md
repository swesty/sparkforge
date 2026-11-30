## Why

Review of the overflow-safe GDN recurrence left three gaps. `verify` starts each separate destination state at zero, so a kernel that skipped storing zeros would still pass. The reference and the kernel pick the softplus branch from the rounded half-sum alone, so an input just above 20 can take the general form. And the infinite-gate scenario says the state is unchanged, although the delta update still runs.

## What Changes

- `verify` fills every separate destination state with a NaN sentinel (and every output with BF16 NaN) before the launch, and fails if any element still holds the sentinel afterwards, in the crafted single steps and in step 1 of the long run.
- The reference and the kernel decide the softplus side from both parts of the exact x = k (s + t): above 20 when s > 20 / k, or s = 20 / k and t > 0; below -20 likewise.
- The infinite-gate scenario says exp(g) = 1 leaves the state undecayed and the delta update still applies, and that the fork's product agrees only while exp(A_log) is finite in FP32; the crafted step and its host test use a unit key and A_log = 128, where that product is NaN.
- The f64 reference forms the exact sum from the inputs themselves while it and its low part are finite (the halves where either overflows), so a subnormal dt_bias is not halved to zero at the ±20 boundary.
- `verify` compares a second slot's source with its initial state bit for bit, so -0.0 written over +0.0 counts as a write.
- The recurrence check takes every output error separately (the long run's and each crafted step's), so a NaN in any of them fails rather than being dropped by `f64::max`.

## Capabilities

### Modified Capabilities

- `kernel-codegen`: the norms-and-gate requirement's infinite-gate scenario is corrected; a new requirement states how the softplus side is chosen.
- `gpu-verification`: the recurrence check's -inf step has a unit key and A_log = 128; a new requirement makes every separate destination element count as written or failed; another compares a second slot's source bit for bit.

## Impact

`src/verify.rs`, `src/gdn.rs`, `src/codegen.rs` (one comparison in the gate), `tests/gdn.rs`, README.
