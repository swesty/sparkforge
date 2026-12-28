# Proposal

## Why

At prefill, Flash Next's HyperConnection mixer reads its streams three times: once to combine them and find each stream's
norm factor, once for the down product and once for the up product. One kernel can do the first two in one read, if it
applies the factor after the product. The factor then lands after a BF16 rounding, where decode applies it before.

Measured on spark-5 (GB10, driver 580.178.04, CUDA 13.0.88), 16,384 tokens:

| | shipped | one pass |
|---|---|---|
| one mixer, 4 alternating pairs | 8.61–8.66 ms | 7.01–7.32 ms |
| whole prefill, 10 alternating pairs | about 3.03 s | 136 ms less (median), faster in all 10 |

On 256 prompt positions the one pass was as close to decode as the shipped kernels are, but it failed one of the four rules
fixed before the run (sparkforge-probes, `SHA-1380-hc-one-pass/`). That is not enough evidence to change the default. It is
enough to keep the kernel, so that a full benchmark can test both versions.

## What Changes

- **Option:** `--hc-one-pass` on `plan`, `emit`, `verify` and `generate`, off by default. Without it, the plan and every
  generated file stay byte-identical.
- **Codegen:** with the option, `hc_prefill_combine_down` replaces `hc_prefill_combine` and `hc_prefill_down`.
- **Verify:** checks the version the plan has, the one pass against f64 with its own rounding order. It also holds the norm
  factors of both versions to 1e-5. The old limit of 1/64 let two planted bugs pass.

## Non-goals

- Changing the default. A full benchmark decides that, in its own ticket.
- Decode's mixer kernels, and quantized HyperConnection weights.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`: the one-pass option of the mixer prefill plan.
- `kernel-codegen`: the one-pass kernel.
- `gpu-verification`: the one pass's checks and the norm factors' limit.
- `gpu-runtime`: the option on `generate`.

## Impact

- `src/plan.rs`, `src/codegen.rs`, `src/hc_prefill.rs`, `src/verify/hc_prefill.rs`, `src/main.rs`, `src/gaps.rs`.
- `tests/hc_prefill.rs`, `README.md`, `docs/kernels.md`, `knowledge/playbooks/hyperconnection.md`.
