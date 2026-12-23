# Proposal

## Why

Lossless 12-bit storage for BF16 decode matrices (`--bf16-storage bf12`, PRs #151 and #153) takes Flash Next's 4K
decode step on spark-5 from 33.4-33.6 ms to 31.44-31.67 ms with the same output tokens, below SHA-916's 32 ms
target. It is off by default, so a plain `generate` still runs the slower step. The form is bitwise lossless, so it
needs no accuracy gate to become the default; what stops a plain flip is that `bf12` is strict: an eligible matrix
whose shape no 12-bit kernel takes fails planning, which would make the default fail on small or differently shaped
hybrid models (the tiny hybrid test checkpoint, hidden 256, has an `lm_head` K that is not a multiple of 512).

## What Changes

- A third BF16 storage choice, `auto`: every eligible BF16 matrix that a 12-bit kernel can take is packed exactly
  as under `bf12`; an eligible matrix no 12-bit kernel takes keeps its stored BF16 form, and a plan note names it
  and the reason. Nothing is silent: the plan lists what is packed and what is kept.
- `auto` becomes the default of `--bf16-storage` on `plan`, `emit`, `load`, `verify` and `generate`.
  **BREAKING (output):** a hybrid model's default plan, byte budget and decode kernels change (Flash Next:
  6.86 GB per token context-free in place of 7.34). Dense and MoE models without an eligible linear plan byte for
  byte as before.
- `bf12` keeps its strict behavior (a matrix it cannot take fails planning); `checkpoint` is unchanged and is the
  way to get the old default.
- A matrix whose data does not fit the 12-bit form (more than 64 escapes in a row, or more than the escape table
  holds) still fails the load under `auto`, naming the tensor and `--bf16-storage checkpoint`. The fit depends on the
  weights, which are read after the plan's memory budget is fixed; Flash Next's checkpoint fits (measured).
- `generate --serve-steps` (dense BF16 step pipe) runs as before with no option or an explicit `--bf16-storage
  checkpoint`, and rejects an explicit `bf12` or `auto`; the new default does not trip it.

Expected effect on GB10: Flash Next's default 4K decode step goes from 33.4-33.6 ms (about 29.8 tok/s) to about
31.4-31.7 ms (about 31.7 tok/s), the `bf12` figure, since `auto` packs the same three linears. Measured with a paired
series on spark-5 at this change's head: six randomized pairs of 4K `generate`, the default against
`--bf16-storage checkpoint`, same output ids required; plus the load's open, copy and read-back seconds for both.

## Non-goals

- Packing further matrices (`hc_up`, routers, PLE projections) or any new kernel. Those are separate changes.
- A lossy format (FP8/MXFP8) for any BF16 matrix (SHA-976, gated on SHA-773).
- Falling back to BF16 after a load-time escape overflow; the load budget stays fixed by shape before data is read.
- Changing the library planning entry point used by tests and tools (`plan::build` stays `checkpoint`).

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`: the storage run option gains `auto` and defaults to it; `auto` keeps an eligible linear that no
  12-bit kernel takes in its stored form with a plan note, where `bf12` fails.
- `weight-loading`: a matrix the plan packs loads in the 12-bit form under `auto` as under `bf12`.

## Impact

- `src/main.rs` (the `Storage` value enum, its default, `--serve-steps`), `src/plan.rs` (`Bf16Storage::Auto`,
  `packs_head`, `packs_down`, plan notes), the loader's storage checks if any branch on `Bf12` alone.
- Tests: `tests/bf12_storage.rs` (auto scenarios), CLI tests that depend on the default plan.
- Docs: README's `--bf16-storage` paragraph and plan example, `docs/performance.md`, the GEMV and HyperConnection
  playbooks ("off by default").
- No kernel source changes; the generated kernels for Flash Next under `auto` are those under `bf12`.
