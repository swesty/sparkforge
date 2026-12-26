# Proposal

## Why

Since `--bf16-storage auto` became the default (SHA-916), Flash Next's two HyperConnection (HC) down linears are stored
in the lossless 12-bit form:

- `hc_down_inject`: N 324, K 10,240, 96 launches per token.
- `hc_down_final`: N 320, K 10,240, one launch per token.

SHA-979 built width variants (M = 2..8) for speculative verify. For HC down there is only a BF16 width kernel, so under
`auto` the manifest lists `gemv_hc_down_inject_m<M>` and `gemv_hc_down_final_m<M>` as `planned`. As a result, a verify
pass on the default storage has no one-launch HC down at width M, and the verify-step estimate sums 9 kernel classes
instead of 11.

MTP (SHA-775) and DFlash2 verify both run at width M on the default storage, so this gap must close before either can be
measured there.

## What Changes

- **Codegen:** a 12-bit HC down width kernel. Each launch rebuilds every weight's exact BF16 bits once, by the 12-bit M = 1
  kernel's by-thread decode, before its PDL wait. Every one of the M tokens then gets the BF16 width kernel's per-token
  combine, grouped RMSNorm and projection, unchanged.
  - Its arguments are the 12-bit HC down kernel's (`P_down`, `table_down`, `escapes_down`, `P_inject`,
    `table_inject`, `escapes_inject`, then the BF16 kernel's activations and outputs).
  - It is generated whenever the 12-bit M = 1 kernel is (a 4-stream down linear in the by-thread layout).
  - The BF16 width kernel's source text does not change.
- **Plan:** the note "`gemv_hc_down_*_m<M>` stays planned: … no 12-bit HyperConnection down width kernel yet" goes
  away. A packed HC linear with no 12-bit M = 1 kernel keeps `planned` widths, as today.
- **Verify:**
  - The 12-bit width variant is checked token by token, bit for bit, against the 12-bit M = 1 kernel, on packed weights
    that have escapes planted, including at stream boundaries. The check covers distinct and equal tokens, with and
    without a pending combine.
  - With `--bench` it is timed on escape-free packed rows over its packed bytes, beside the 12-bit M = 1 kernel's
    escape-free time from the same run.
  - Each HC down width row records its registers and CTAs per SM.
- **Spec:** kernel-codegen's "A linear stored in 12 bits has a 12-bit width variant" loses its HC down exception (added
  by SHA-979). gpu-verification's default-storage estimate scenario changes from 9 to 11 classes.

**Expected effect on GB10** (unverified arithmetic; claims 4 to 9 of the SHA-1322 planning check, 2026-12-25):

- **Kernel time:** the BF16 width kernel measured 34.0 µs at M = 2 and 80.1 µs at M = 8, about 7.7 µs more per token
  (probes:runs/2026-12-24-SHA-979-widths-merged-checkpoint). The 12-bit kernel reads 4.98 MB of packed weights in
  place of 6.63 MB, which is 6 µs less at 262.6 GB/s. Expect about 28 µs at M = 2 and about 74 µs at M = 8.
- **Against the fallback:** the alternative at width 8 is eight 12-bit M = 1 launches at about 24.5 µs each
  (escape-free). The width kernel would save about 120 µs per `hc_down_inject`, roughly 10 ms per width-8 verify step
  over 96 launches.
- **How it will be measured:** `verify configs/qwen3.8-flash-next-nvfp4.json --bench --verify-rows 2,3,4,5,6,7,8` on
  spark-5 under the default storage. Each width's 12-bit HC down rows are read beside the 12-bit M = 1 rows. The width-5
  and width-8 estimates then sum 11 classes and can be compared with the checkpoint run's 49.74 / 70.95 ms.

## Non-goals

- Computing each token's combine and norm once instead of once per CTA. The BF16 width kernel also redoes this work, and
  it is the likely cause of the 7.7 µs per token (unverified). It is a separate change for both storages, to be decided
  by this change's measured slope.
- A 12-bit HC up linear, or 12-bit storage for any other linear.
- MTP or DFlash2 verify themselves (SHA-775, SHA-884).
- Any change to the M = 1 kernels.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-codegen`:
  - "A linear stored in 12 bits has a 12-bit width variant" now covers HC down: its width variants are generated with
    the 12-bit HC down kernel's arguments.
  - A new requirement covers how the 12-bit HC down width kernel decodes once per launch and keeps the M = 1 bits.
- `gpu-verification`:
  - New requirements: the 12-bit HC down width variant is checked against the 12-bit M = 1 kernel with planted escapes,
    and timed escape-free over its packed bytes.
  - "The verify-step estimate sums only generated kernel classes": the default-storage scenario changes to 11 classes.
  - "A width row records its occupancy": now also covers the HC down width rows.

## Impact

- `src/codegen.rs`: the HC down width template, filled once for BF16 and once for 12 bits. `hc_width_source` and
  `width_kernels` drop the planned branch for 12-bit HC down.
- `src/plan.rs`: the HC down planned note is removed.
- `src/verify.rs`: the HC down path of `hc_widths` gains packing, planted escapes, packed bench copies, an escape-free
  M = 1 reference time, and occupancy.
- `tests/verify_rows.rs`: `a_12_bit_hyperconnection_down_width_is_listed_as_planned` becomes a test that the variants
  are generated.
- `knowledge/playbooks/hyperconnection.md` and `gemv-m2-5.md`: the measured rows once the GB10 run is in.
- No plan JSON or cache-key change without `--verify-rows`.
