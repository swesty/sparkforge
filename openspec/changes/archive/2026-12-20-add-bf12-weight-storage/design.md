# Design

## Context

See proposal.md for the motivation and the measurements. The pieces this change touches:

- The hybrid engine loads weights through a load plan built from the checkpoint's headers
  (`src/load_plan.rs`): each GPU buffer is a list of pieces, and a piece is either a stored tensor or bytes produced
  at load time (`PackedFp4`, `Scales`). The plan's byte total is checked against what is allocated.
- `gemv_lm_head` is the BF16 `GEMV` template (`src/codegen.rs`): 8 warps per block, 4 rows per warp at Flash Next's
  shape (7,760 blocks). Lane L of a warp loads 16-byte vector `L + 32 s` of each row, for steps `s = 0 .. K/256 - 1`,
  and sums its products in step order; a warp reduction gives the row.
- The engine binds kernel arguments by name (`src/engine/binding.rs`, stage `Head`).

## Goals / Non-Goals

**Goals:**

- Outputs bitwise equal to the BF16 GEMV, so nothing downstream (sampling, the correctness gate, transcripts) can
  change, and no logprob check is needed to turn the option on.
- A load budget known from headers alone.
- The same launch shape as the BF16 GEMV, so occupancy and wave counts carry over.

**Non-Goals:**

- A general escape path for matrices that fit badly. They fail the load.
- Tuning the launch shape for the smaller rows. That is SHA-974's question.

## Decisions

1. **Per-row exponent window, 4-bit codes, escapes in a side table.** This is DGPP's bf12 format idea (Apache-2.0).
   On Flash Next every BF16 matrix fits: escapes are 1.3e-4 to 9.5e-4 of the weights and no row has more than 29
   (sparkforge-probes `SHA-916-decode-byte-budget/README.md` §4). Alternative: a 5-bit code with no escapes. It would
   take 13 bits a weight and awkward loads, and still not cover every exponent.

2. **A row layout built for sparkforge's lanes.** A row of K weights is K/256 steps. Its packed form is, in order:
   one 512-byte segment per pair of steps holding the sign and mantissa bytes (lane L's 16 bytes at offset 16 L: 8
   for each step), then one 512-byte segment per four steps holding the exponent nibbles (lane L's 16 bytes: 4 per
   step, element j at bits 4j). A last group of two steps takes 256 bytes (8 per lane). Every load is 16 or 8 bytes,
   aligned, and each lane reads exactly the elements it owns in the BF16 GEMV. K must be a multiple of 512.
   Alternative: DGPP's exact layout. Its lane ownership differs from our GEMV's, so outputs would not be bitwise
   ours.

3. **Loads for a group of four steps are issued before any arithmetic** (three loads per row per lane: two mantissa
   vectors and one exponent vector; with 4 rows per warp, 12 loads in flight). Loading two steps at a time needs
   fewer registers (64 against 80) and read the same bandwidth standalone, but inside `verify` it was slower in 4 of
   4 alternating runs on spark-5 (3,989-4,053 us against 3,884-3,953 us), so the four-step form was kept
   (sparkforge-probes `SHA-916-decode-byte-budget/bf12-variants/`).

4. **Row table: two 32-bit words per row** (the index of the row's first escape, and the base shifted to the f32
   exponent position), with one closing entry. Each row's base is read once. A lane that meets code 15 reads the
   row's escape range from the table and scans those escapes for its column (a branch taken on about 1 in 10,000
   weights). Holding the ranges in registers instead cost 10 registers a thread (90 against 80, 2 CTAs per SM
   against 3) for no measured gain. The per-row limit is 64, so the scan is bounded.

5. **Fixed escape table: one entry per 512 weights** (4 bytes each, 0.4% of the BF16 bytes). That is twice the
   worst tensor group measured (9.5e-4) and 14 times `lm_head`'s rate. Exceeding it, or the per-row limit, fails the
   load. Alternative: size the table from a first pass over the data. The load plan would then depend on the
   weights, which the loader's budget check and admission rule do not allow.

6. **A run option, not a config key or a new weight format.** The checkpoint's format is still BF16; storage is the
   engine's choice. `--bf16-storage` sits with `--format` and `--no-pdl` on the commands that plan or run. It is off
   by default until the step measurement is in; flipping the default is a later decision.

7. **Packing happens in the loader's piece mechanism.** Three new piece kinds (packed rows, row table, escape
   table) for one source tensor. The packer reads the BF16 tensor once, packs rows in parallel on the host and
   writes the three buffers. The read-back check unpacks and compares with the stored tensor.

8. **`verify` owns the bitwise claim.** A host test covers the packer's round trip; the GPU row compares the two
   kernels' outputs bit for bit on weights with planted escapes.

## Risks / Trade-offs

- [The step gain is smaller than the isolated gain] → the paired 4K step series decides; the option stays off by
  default until it shows a gain.
- [A future checkpoint does not fit] → the load fails with a message naming the option; `checkpoint` storage always
  works.
- [Load time grows by the packing pass] → 1.27 GB packed across the host's cores; measure it and report it in the PR.
- [More registers than the BF16 GEMV] → check the compiled kernel's register count and resident blocks per SM
  before timing (the BF16 head runs 5 blocks per SM at 44-48 registers).

## Open Questions

- Whether `--bf16-storage bf12` becomes the default after the step measurement.
