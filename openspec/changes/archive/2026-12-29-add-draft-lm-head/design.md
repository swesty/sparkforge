# Design

## Context

`GEMV_FP4` already computes a dense W4A16 product from tile-packed E2M1 codes and S0E5M3 scales, at one row and at
widths 2 to 8 with row bits that do not depend on the width. Until now its weights came from checkpoints that store
NVFP4. Flash Next stores `lm_head` in BF16, so the copy has to be made while loading.

vLLM makes the same copy (`layers/quantization/online/nvfp4.py`, on by default for its Flash Next MTP layer through
`VLLM_MTP_NVFP4_LM_HEAD`): global scale 6 x 448 / max |w|, one E4M3 scale per 16 values from the block's largest value,
BF16 activations.

## Goals / Non-Goals

**Goals:** a 4-bit head that draft kernels can launch at 1 to 8 rows, and a loader that makes it from the checkpoint.
**Non-goals:** see the proposal.

## Decisions

### D1. The copy is a second linear, not a storage mode of `lm_head`

`Plan::with_draft_head(widths)` appends a GEMV named `lm_head_draft` to a finished plan. A storage mode would make the
kernel that decides tokens lossy. A separate name means a consumer has to ask for the copy, and a test can show that
the decode program never does. It is a method on the plan, like `with_hc_one_pass`, so `PlanOpts` and every plan made
without it stay as they are.

The copy is not a decode op: a plain step never reads it. It adds to resident memory and not to bytes per token.

### D2. vLLM's global scale, and a searched scale per block

g = 6 x 448 / max |w| puts the largest block's scale at 448, the largest E4M3 value. Each block starts
from the scale vLLM uses, E4M3(max x g / 6), tries the E4M3 values from 6 steps below it to 1 above, and keeps the one
with the least squared error. Each code is E2M1(w x g / scale). The kernel's global scale is 1 / g. Zero blocks get scale 0. A
matrix with a NaN or an infinity is refused, naming the tensor.

*Alternative:* vLLM's scale without the search. On the 88 drafts recorded from vLLM's DFlash2 drafter, the search kept 73
drafts and vLLM's scale 70, and its score error was 9% smaller (0.197 against 0.217, sparkforge-probes
`SHA-781-draft-head`). Three drafts of 88 is a weak result alone; the smaller error holds for every weight. The kernel
and the bytes read are the same, so the search costs only load time.

### D2a. The draft head loads one K tile per group at up to 4 rows

The dense NVFP4 kernel issues the loads of 4 K tiles before their math. The draft head's kernels issue 1 at 1 to 4 rows,
which frees registers for one more block per SM (6 for 5 at one row, 3 for 2 at four). In a prototype on spark-5 the
read fell from 1,479 to 1,427 us at one row and from 1,495 to 1,457 at four (sparkforge-probes
`SHA-781-draft-head/shapes-2026-12-29.txt`). In `verify` the one-row kernel takes 1,485 us, for 1,602 with groups of 4 in another
run; at 2 to 4 rows the difference is within the spread between runs. The order of the sums is the same, so the output bits are too. From 5 rows
no more blocks fit, and the kernel is unchanged. K splits, 512- and 1,024-thread blocks and a K-major tile order were timed
in the same run; none was faster by more than the spread.

### D3. Quantize once per load, on the host, and keep the result for the pass

A packed tile spans 64 rows and the tile order is K-major, so one packed piece needs every row of the matrix. The loader
reads the matrix twice (largest value, then codes) on the fill threads and keeps codes and scales in the load's pass.
Pieces of whole K tiles are then packed from it in parallel. It costs 357.6 MB of host memory for the pass, which
admission counts.

*Alternative:* quantize on the GPU. It would be faster, but the read-back would then check the GPU against itself, and
the load is a second or two.

### D4. The read-back compares codes, not packed bytes

The loaded tiles are unpacked and compared with codes quantized again from the checkpoint, so a packing error shows as
well as a copying error. `load-weights --draft-head` reads back every byte; the engine's loads sample large buffers as
they do for other weights.

### D5. The real copy is checked without loading the model

`load-weights --draft-head` loads only the three buffers (0.36 GB), so it runs beside the vLLM lane. It launches the
generated one-row kernel on them and compares the scores with an f64 product of the decoded codes. It also reports how
far they are from the BF16 matrix's product, which is the quantization error and not a failure.

## Risks / Trade-offs

- **Lower acceptance from 4-bit drafts.** A wrong draft costs time and never changes output. vLLM's MTP accepts 3.04
  tokens a round with its 4-bit head against sparkforge's 3.06 with the full head on the same prompts. DFlash2 with a
  4-bit head has no published measurement (vLLM uses 8-bit there), so SHA-884 measures it.
- **The GEMV stays under 250 GB/s at most widths:** 241 GB/s at one row and 211 to 249 at 2 to 8, against 262.6 measured peak.
  One row takes 1.485 ms, inside the 1.6 ms target.
