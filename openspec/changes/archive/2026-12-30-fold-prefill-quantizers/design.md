# Design

## Context

See proposal.md for the motivation. The prototypes, their byte checks and their timings are in sparkforge-probes
`SHA-1457-quantizer-folds/`. All times are measured on spark-5 (GB10, driver 580.178.04) on 2026-12-30.

| kernel | registers | local memory | blocks per SM |
|---|---|---|---|
| `gdn_prefill`, its MXFP8 form | 128, 128 | 16 B, 16 B | 1 |
| `hc_prefill_up`, its MXFP8 form | 114, 128 | 0, 0 | 2 |
| `qsa_prefill_attention`, its MXFP8 form | 166, 168 | 0, 0 | 2 |
| the two MoE quantizers, the merged one | 37, 40 | 0, 0 | 6 |

Those are nvcc's numbers. sparkforge compiles with NVRTC, whose loaded kernels take the same registers and blocks per SM, except 168 registers
for `qsa_prefill_attention`, 36 for `quant_fp4_rows`, and 32 B of local memory in both `gdn_prefill` forms (`mutants.txt`).

## Goals / Non-Goals

**Goals:** the prototypes' kernels in the prompt chunk and the MoE layer call, with every output byte kept.

**Non-Goals:** dropping the BF16 rounding before a quantizer. That could improve accuracy, but the output would no longer be
comparable byte for byte.

## Decisions

**D1. Each stage has two forms made from one template.** Only the last step, which stores the output, is a parameter. The
source of the BF16 forms must stay byte-identical, which a test checks. A second copy of each kernel was the alternative; it
would let the two drift apart.

**D2. The caller picks the form by the output it gives.** `Rows` is either one BF16 range or a pair of MXFP8 ranges, so a
chunk cannot ask for one format and hand over the other's buffers. The checks before a launch use the same type for sizes,
alignment and overlap.

**D3. The mixer's MXFP8 form exists only where something reads it.** It is planned when `gdn_in_proj` or `qsa_in_proj` has
an MXFP8 GEMM. GDN's and QSA's forms need no condition, because their plans already require those GEMMs.

**D4. One launch quantizes x for both kinds of expert.** The alternative was to write the NVFP4 rows in the MoE's
`hc_prefill_up`, which saved 310 µs a layer against 352 µs and spilled 8 bytes a thread. The shared expert's quantizer
already runs in every layer call, and the routed experts run after it, so its rows are ready in time.

**D5. The separate quantizers stay generated.** `quant_mx8_rows` is still what the MXFP8 GEMM checks and the shared expert's
separate steps use, and `quant_fp4_rows` what the grouped checks use. Both are the merged kernel's reference.

**D6. The new forms are checked against the host quantizer of the BF16 form's own output.** Any difference in a byte fails.
The host quantizer is defined for finite values only, so where the output holds a NaN the byte must be a NaN code, and the
whole output is also compared with what `quant_mx8_rows` makes of it.
Checking them against f64 was the alternative. MXFP8 has steps of 1/16 to 1/8 of a value, so that check would have to allow a
whole step wherever a value lies near a threshold, and could not see a wrong scale choice there.

## Risks / Trade-offs

- [The mixer's form uses all 128 registers that two blocks per SM allow, and NVRTC may allocate more than nvcc] → Measured:
  the loaded kernel takes 128 registers and no local memory, and two blocks fit. An edit that adds a register would halve that.
- [A stage saves less inside a prompt than alone, because its rows are still in L2 there] → Measured in
  one session: 2,629 ms to the first token against 2,730 and 2,729 on `main`. Alone, the savings add up to about 108 ms.
- [Another branch edits the same kernels (SHA-1433, SHA-1466, SHA-1315)] → Whichever lands second merges `main` and
  regenerates the digests. The BF16 forms stay for callers that need them.

## Migration Plan

One PR. Reverting it restores the separate quantizers.
