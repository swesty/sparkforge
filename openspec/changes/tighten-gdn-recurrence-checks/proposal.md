## Why

Review of the overflow-safe GDN recurrence left three gaps. `verify` starts each separate destination state at zero, so a kernel that skipped storing zeros would still pass. The reference and the kernel pick the softplus branch from the rounded half-sum alone, so an input just above 20 can take the general form. And the infinite-gate scenario says the state is unchanged, although the delta update still runs.

## What Changes

- `verify` fills every separate destination state with a NaN sentinel (and every output with BF16 NaN) before the launch, and fails if any element still holds the sentinel afterwards, in the crafted single steps and in step 1 of the long run.
- The reference and the kernel decide the softplus side from the exact x = 2 (s + t): above 20 when s > 10, or s = 10 and t > 0; below -20 likewise.
- The infinite-gate scenario says exp(g) = 1 leaves the state undecayed and the delta update still applies; the crafted step and its host test use a unit key.

## Capabilities

### Modified Capabilities

- `kernel-codegen`: the norms-and-gate requirement's infinite-gate scenario is corrected; a new requirement states how the softplus side is chosen.
- `gpu-verification`: the recurrence check's -inf step has a unit key; a new requirement makes every separate destination element count as written or failed.

## Impact

`src/verify.rs`, `src/gdn.rs`, `src/codegen.rs` (one comparison in the gate), `tests/gdn.rs`, README.
