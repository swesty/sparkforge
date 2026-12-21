# Design

## Context

See proposal.md for the motivation and the measurements. What the change builds on:

- 12-bit storage exists for `lm_head` (`src/bf12.rs`, archived change `2026-12-20-add-bf12-weight-storage`): a
  sign-and-mantissa byte and a 4-bit exponent code per weight against a per-row base, a row table, an escape table
  of one entry per 512 weights, a per-row limit of 64 escapes. Its one row layout serves the GEMV, where a lane
  owns chunks spread over steps of 256 columns.
- The down kernel (`HC_DOWN` in `src/codegen.rs`) launches one block of `hidden / 8` threads per output row.
  Thread t owns 16-byte chunk t of each of the 4 streams: 4 loads of 16 bytes, issued before `pdl_entry()` so
  they stream during the previous kernel's last wave. Rows past the low rank come from a second matrix, the
  injection rows. It holds 69 registers a thread, 2 blocks per SM.
- On Flash Next every down matrix and every injection matrix fits the 12-bit form: no row over 64 escapes, at
  most 27 in a down row, at most 41 in a 4-row injection matrix against a table of 80 (sparkforge-probes
  `SHA-916-decode-byte-budget/README.md` §4 and §9).
- The engine binds kernel arguments by name and `engine::weights::assemble` turns a binding into loader buffers.

## Goals / Non-Goals

**Goals:**

- The down kernels' three outputs bitwise equal to the BF16 kernel's, so nothing downstream changes.
- Each thread's packed bytes in as few loads as possible, all issued before the dependency wait.
- No change to launch shape, reduction order, PDL edges or shared memory.

**Non-Goals:**

- A layout for an arbitrary number of chunks per thread.
- Recovering the part of the byte saving the step does not show (0.24 of 0.61 ms): that is the window's own
  loss, which other tickets own.

## Decisions

1. **A second row layout, by thread, with no parameter.** Thread t of K / 32 owns chunks t, t + K/32, t + 2K/32
   and t + 3K/32 (its chunk of each of 4 streams). The row is a mantissa region of K bytes (thread t's 32 bytes at
   32 t) and an exponent region of K / 2 bytes (thread t's 16 bytes at K + 16 t). Three aligned 16-byte loads per
   thread. Alternatives: reuse the by-lane layout (a down thread's chunks would sit in four different step pairs:
   4 loads of 8 bytes and 4 of 4, eight loads where the kernel already stalls on load throttling); a layout with
   the stream count as a parameter (nothing uses it, and 4 chunks is what makes both regions whole 16-byte loads).

2. **The layout travels with the buffers.** `bf12` gets a `Layout` (by lane, by thread) taken by the row packer,
   the unpacker and the width check; the load plan's three piece kinds carry it; the engine's binding names it
   (the head stage binds by lane, the mixer stages by thread). The row table and escape table do not depend on
   it, so the escape limits, the single read per load and the read-back check are shared code.

3. **Packed bytes and the base are loaded before the wait; decoding happens when a stream is used.** A thread
   holds 3 load vectors and the row's base (13 registers) where the BF16 kernel holds 4 vectors (16). Decoding all
   32 weights up front would hold 32 floats. The escape range is read from the row table only when a thread meets
   an escape code, as in the GEMV; both tables are weights, so reading them on either side of the wait keeps the
   kernel's PDL contract.

4. **One template for both down kernels and both matrices.** Rows below the low rank read the down matrix's three
   buffers, rows past it the injection matrix's; the final mixer passes null for the injection three. This mirrors
   the BF16 kernel's `W_down` / `W_inject` pair.

5. **The same arithmetic text as `HC_DOWN`.** The 12-bit kernel differs from it only in how `w[s]` is produced:
   the combine, the sums of squares, the norm, the `fmaf` chain per stream and both reductions are the same
   expressions in the same order, so the compiler has no reason to contract them differently. `verify` checks the
   bits rather than trusting this.

6. **`bf12` packs every eligible linear.** No per-linear switch: the step series compares main and this branch,
   both run with `--bf16-storage bf12`, so the base packs `lm_head` only and the change adds the down kernels.

7. **A mixer with another stream count fails planning** when `bf12` is selected, naming the linear, rather than
   leaving the down kernels in BF16 with a note: a model that wants `bf12` for its head alone has no way to ask,
   and that case does not exist yet. Recorded as an open question.

8. **`verify` reuses the existing HyperConnection check.** The down check runs on packed weights with its
   reference, no-combine and replay cases unchanged, and adds the BF16 kernel (compiled in a second engine from
   the same plan without packing, as the 12-bit GEMV check does) for the bitwise comparison, the two negative
   controls, and the BF16 timing. The escapes are planted with `bf12::plant_escapes`, extended to place them per
   stream.

## Risks / Trade-offs

- [The decode work makes the kernel slower than the saving] → `verify --bench` plain and PDL-chained rows against
  the BF16 kernel in the same run, before any lane stop; the step series decides adoption.
- [The real gain is under the 0.243 ms ceiling, or inside the noise] → the option stays off by default either way;
  the result is recorded as measured, gain or not.
- [More registers, fewer resident blocks] → read the register count of the generated kernel; the BF16 kernel is
  at 69 (2 blocks per SM) and forcing 3 did not help it.
- [Load time: 193 more matrices packed] → 643.6 MB of source read once; measure the load line in the step series.
- [A future checkpoint's mixer does not fit] → the load fails by name; `checkpoint` storage always works.

## Open Questions

- Should a model with a mixer the 12-bit down kernel does not support still be able to pack its head?
- Whether `bf12` becomes the default once the mixers and routers are packed.
