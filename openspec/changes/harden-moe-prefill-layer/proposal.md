## Why

The MoE-layer prefill call (SHA-777) merged with six review findings left open: five from codex cycle 6 on PR #163, one from the archive PR #165. None changes a measured result. Each is a way a check can pass when it should fail:
- a device launch can run on scales that were never read from its own buffers;
- a poisoned route table can be read or launched without a rebuild;
- the router tie check accepts a selection that only the higher-id side of an exact tie could give;
- a block with scale byte 0 can carry nonzero codes;
- the bench can time zero layers and report 0 ms;
- a spec scenario promises no NaN in the output even when the layer's own arithmetic overflows.

## What Changes

- A device launch takes only a layer whose scales the check read from the layer's own buffers (`GroupedLayer::read_back`). A layer checked with scale contents a caller supplied is refused before the router launches.
- `DeviceRoutes::invalidate` marks the table unbuilt before it writes, and is visible only inside the crate. Reading the table back or binding it fails until a rebuild succeeds.
- `ids_match_f64` applies the lower-id tie rule where interval ends touch.
- The intermediate stage counts a block with scale byte 0 and a nonzero magnitude code as bad.
- The bench uses the one route-file list the table check used, and `BenchSums::new` fails on zero layers.
- The accumulator-overwrite scenario holds only when the layer's shared and routed contributions are finite.

No kernel changes, so prefill does not get faster or slower.

## Non-goals

- Changing any generated kernel, or how a layer is timed.
- Handling f32 overflow in the shared expert. It is the computation's own result, not stale accumulator data.

## Impact

- Specs: kernel-codegen and gpu-verification (MODIFIED requirements).
- Code: `src/moe_prefill.rs`, `src/verify/moe_layer_prefill.rs`.
- Tests: `tests/moe_layer_prefill.rs`, `tests/moe_layer_prefill_gpu.rs`.
