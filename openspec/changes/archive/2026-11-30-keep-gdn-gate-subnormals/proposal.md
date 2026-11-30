## Why

The kernel-codegen requirement "The GDN gate's softplus side follows the exact input" says `gdn_recurrence` holds x = a + dt_bias exactly as 2 (s + t) from the FP32 halves. The module is built with `--use_fast_math`, under which plain f32 operations flush subnormal inputs and results to zero. Half of any BF16 dt_bias below 2^-125 in magnitude is an FP32 subnormal, so the kernel flushes it, and at exactly a = ±20 takes the general side where the exact x is past the threshold. The output difference is below FP32 resolution, but the kernel does not do what the requirement says.

## What Changes

- `gdn_recurrence` widens a and dt_bias from their BF16 bits, halves them and forms the two-sum with IEEE `mul.rn`/`add.rn`/`sub.rn` (no `.ftz`), and reads the low part's sign from its bits, so a subnormal half or low part survives fast math and decides the side.
- The requirement says the kernel's halves are formed and compared with subnormals kept, and gains a scenario for a BF16-subnormal dt_bias at ±20.

## Capabilities

### Modified Capabilities

- `kernel-codegen`: the softplus-side requirement states that the kernel keeps subnormals in its halves and two-sum, with a scenario at a = ±20, dt_bias = ±2^-130.

## Impact

`src/codegen.rs` (the gate's halves, two-sum and side test in `gdn_recurrence`), `tests/gdn.rs`, README. One extra handful of instructions per CTA; no change to the recurrence's timing is expected.
