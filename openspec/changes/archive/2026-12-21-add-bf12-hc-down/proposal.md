# Proposal

## Why

With `lm_head` in the 12-bit form the 4K decode step on GB10 is 32.00-32.11 ms, at or just above SHA-916's 32 ms
target, and the HyperConnection down kernels still read 643.6 MB of BF16 weights per token. A timing-only
experiment (each down thread skipping a quarter of its weight loads) shortened the step by 0.243 ms in six of six
randomized pairs, so fewer down bytes do reach the step, where two faster down kernels at the same bytes had not.

## What Changes

- `--bf16-storage bf12` also stores each HyperConnection mixer's down matrix (`input_mix_weight_down.weight`,
  320 x 10,240 on Flash Next) and injection matrix (`block_inject_weight.weight`, 4 x 10,240) in the lossless 12-bit
  form. `checkpoint` storage, the default, is unchanged.
- The 12-bit form gains a second row layout, by thread: the 48 packed bytes one thread of the down kernel owns
  are contiguous (32 sign-and-mantissa bytes, then 16 exponent bytes in their own region), so a thread issues 3
  loads of 16 bytes before its dependency wait where the BF16 kernel issues 4.
- `gemv_hc_down_inject` and `gemv_hc_down_final` get a 12-bit variant of the down kernel that rebuilds each
  weight's BF16 bits in registers and keeps the BF16 kernel's arithmetic, so the combined state, the normalized
  streams and the down rows are bitwise the BF16 kernel's.
- The planner counts the packed bytes for those two linears and refuses a mixer shape the 12-bit kernel does not
  support.
- `verify` checks the 12-bit down kernel bitwise against the BF16 down kernel, keeps its existing reference and
  replay checks, and times both under `--bench`.

**Expected effect on GB10.** The down kernels read 482.9 MB per token in place of 643.6 MB. The measured ceiling
for the step is 0.243 ms (mean of six pairs, 0.200-0.313 ms; sparkforge-probes
`SHA-916-decode-byte-budget/README.md` §10): the experiment had the 12-bit load pattern and no decode work. Whether
the real kernel reaches it is unverified; it will be measured with `verify --bench` (plain and PDL-chained rows)
and a paired 4K decode step series against main with `--bf16-storage bf12` on both sides.

## Non-goals

- `gemv_hc_up`, the routers and the PLE projections. Each reads other kernels; each is a later change under
  SHA-916.
- A way to pack `lm_head` without the mixers, or the reverse. `bf12` packs everything eligible.
- Mixers with a stream count other than 4. The by-thread layout is built for 4 chunks per thread; another count
  fails planning.
- Changing the down kernel's launch shape, its reduction order or its PDL behaviour.
- Making `bf12` the default.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`: which linears `bf12` storage covers, and the bytes a packed down linear is budgeted at.
- `weight-loading`: a 12-bit matrix is laid out for the kernel that reads it; the by-thread layout.
- `kernel-codegen`: a 12-bit HyperConnection down kernel whose outputs are bitwise the BF16 kernel's.
- `gpu-verification`: that kernel is checked bitwise against the BF16 down kernel and timed beside it.

## Impact

- `src/bf12.rs` (a row layout parameter), `src/load_plan.rs` and `src/engine/weights.rs` (pieces and bindings
  carry the layout), `src/plan.rs` (eligibility, bytes), `src/codegen.rs` (a 12-bit `HC_DOWN` variant),
  `src/engine/binding.rs` (the mixer stages), `src/verify.rs` (the HyperConnection check), tests and docs.
- Load: 193 more matrices are packed on Flash Next (97 down, 96 injection), 643.6 MB of source.
- `knowledge/playbooks/hyperconnection.md` gains the experiment, the kernel's rows and the step result.
