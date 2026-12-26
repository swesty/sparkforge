# Design

## Context

Motivation and scope: see proposal.md. Current code at main `e9acd18`:

- **`HC_DOWN_BF12`** (`src/codegen.rs`), the 12-bit M = 1 down kernel. One CTA of 320 threads per output row. Before
  `pdl_entry()`, each thread loads its 32 sign-and-mantissa bytes (`a`, `b`), its 16 exponent bytes (`ex`) and the
  row's `base`. Inside the stream loop it calls `decode8` per stream, which gives exact BF16 bits; escapes come from the
  row's `range` in the escape table. The kernel uses 62 registers (measured, SHA-916).
- **`HC_DOWN_ROWS`**, the BF16 width kernel. It loads `uint4 w[S]` (S = 4: 16 registers of packed BF16) before
  `pdl_entry()`. Then, for each of M tokens in order (`#pragma unroll 1`), it runs the M = 1 kernel's combine, grouped
  RMSNorm and dot product. Every token has the M = 1 bits (measured, SHA-979 checkpoint run).
- **`width_kernels`** lists a 12-bit HC down width as `planned` with `HC_DOWN_BF12_ARGS`, and `plan.rs` adds a note.
- **`hc_widths`** (`src/verify.rs`) checks and times only BF16 weights (`ops.w_down`, `ops.w_inject`). The M = 1
  12-bit path (`hc_down`, `hc_time_bf12`, `DownWeights`) already packs, plants escapes and times escape-free rows.

The SHA-1322 planning check (Linear, 2026-12-25) lists the claims this design rests on. This page cites them as
"claim n".

## Goals / Non-Goals

**Goals:**
- Each token's outputs have the bits of the 12-bit M = 1 kernel.
- The 12-bit weight bytes are read and decoded once per launch.
- The BF16 width kernel's generated text does not change.

**Non-Goals:**
- Changing the per-token prologue (see proposal Non-goals).
- Tuning the launch shape. The width kernel keeps one CTA of 320 threads per row, as both M = 1 down kernels do.

## Decisions

### D1. Decode once into packed BF16 registers, before the PDL wait

Each thread runs `decode8` once per stream, before `pdl_entry()`. It packs each pair of rebuilt floats into BF16 bits:
`(__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xffff0000)`. That shift is exact, because `decode8` returns a
float whose low 16 bits are zero. The result is `uint4 w[S]`, the same registers the BF16 width kernel loads. From
there the per-token body is the BF16 width kernel's, character for character.

- **Why:** the per-token arithmetic then sees bit-identical weights in the same registers. Claim 3 (bitwise equal to
  the 12-bit M = 1 kernel) follows from two measured equalities: `HC_DOWN_BF12` matches `HC_DOWN` (SHA-916), and
  `HC_DOWN_ROWS` matches `HC_DOWN` per token (SHA-979). Decoding happens once, not M times. Escape lookups for the
  64-escape test row also happen once (claim 7).
- **Alternative: keep `a`, `b`, `ex` (12 registers) and decode inside each token's stream loop.** This uses 4 fewer
  registers but does M times the decode ALU work and M times the escape lookups. It is kept as the fallback if D1
  spills or drops below 2 CTAs per SM (claim 8). The fallback has the same bits.
- **Alternative: decode into shared memory.** Rejected. Each thread uses only its own 32 weights, so shared memory
  would add a barrier and traffic for nothing.

### D2. One template for both storages

`HC_DOWN_ROWS` becomes a template with three placeholders:

- the namespace preamble (`@BF12NS@`: the static asserts, `ROW` and `@DECODE8@`);
- the weight parameters (`@WPARAMS@`);
- the weight prologue (`@WLOAD@`).

The BF16 fill reproduces today's text byte for byte. The 12-bit fill takes `HC_DOWN_BF12`'s preamble, parameters and
by-thread loads, plus D1's decode loop.

- **Why:** a second copy of the 60-line per-token body could drift from the BF16 one. One body keeps the 12-bit kernel
  on the measured BF16 arithmetic.
- **Check:** during apply, the checkpoint storage's generated `gemv_hc_down_*_m<M>` source is diffed against main's
  (task 1.2).

### D3. Generated under the M = 1 kernel's condition

A 12-bit HC down width variant is generated exactly when `hc_bf12_generated` holds for its linear (4 streams,
by-thread layout). Otherwise it stays `planned`, as its M = 1 kernel does. In `width_kernels`, the M = 1 argument check
accepts `HC_DOWN_BF12_ARGS` when the linear is packed. The `planned` branch and the plan note are removed.

### D4. Verify reuses the M = 1 12-bit machinery

In `hc_widths`, the down path for a packed linear does the following:

- It plants stream-boundary escapes and packs both matrices by thread, as `hc_down` does.
- It launches both kernels through `DownWeights::bf12`. The M = 1 reference `f1` is then the 12-bit M = 1 kernel.
- The token checks, the f64 errors and the named tokens stay as they are.

With `--bench`:

- It times zeroed packed rows and tables over rotated copies, sized by packed bytes. Copies cover at least three
  times L2, as `hc_time_bf12` does; the playbook warns that under-rotation read 265 GB/s.
- It reports GB/s over the packed bytes against the 12-bit M = 1 kernel's escape-free GB/s. The M = 1 row records that
  figure when it is timed, because `rows.gbs(base)` holds the M = 1 time with escapes, which one 64-escape row sets.

### D5. Occupancy on HC down width rows

Each HC down width row, BF16 and 12-bit, records `num_regs` and CTAs per SM from the CUDA occupancy API for its 320
threads. There is no plan comparison, because the HC plan assumes no residency. This settles claim 8 on GB10. The
compile-only `nvcc -Xptxas -v` check (task 1.4) settles it before the lane stop.

## Risks / Trade-offs

- **[Register pressure]** D1 adds the decode temporaries before the wait.
  → Mitigation: the CPU-only `nvcc` check first. If the kernel spills or gets fewer than 2 CTAs per SM, use D1's
  fallback.
- **[The 7.7 µs/token slope persists]** The 12-bit width kernel cannot be faster per token than the BF16 one: only the
  intercept falls (claim 6).
  → Accepted. The measured slope decides the prologue follow-up.
- **[Bench on zeroed rows hides escape cost]** Width timings are escape-free.
  → The bit check runs on escaped rows. Escape decode happens once per launch, so its cost does not scale with M.
- **[The BF16 template fill drifts]**
  → Task 1.2's diff, plus the existing BF16 width bit check, which the checkpoint run covers.

## Migration Plan

No plan JSON or cache-key change without `--verify-rows`. With widths under `auto`, the manifest's HC down variants
change from `planned` to `generated`, and consumers that skipped them now get kernels. Rollback is a revert.
