## Context

Numbers are from spark-5 (GB10, driver 580.178.04, CUDA 13.0.88), sparkforge `963ea31` plus the patches in sparkforge-probes `SHA-1341-bench-warmup`. A difference is "real" there when an exact randomization test gives p <= 0.01 in each of three runs and the mean is at least 1%, a rule written before the runs.

## Decisions

**1. Evict by reading, then wait, then warm up.** The read replaces setup's lines without leaving dirty ones (SHA-1319). The wait matters because launches queued directly behind the read ran slower. After it, rewriting the row's own copies or 72 MiB of other memory just before the timer made no real difference on any row (stage 5, 12 of 12 runs).

**2. Count the warm-ups in the numbering.** Timed launches are numbered from 3, so a rotation of more than 3 copies never times a copy a warm-up just read. This fixes `gdn_recurrence`, the one row where the reuse was real. Benches that check their final launch's outputs compute that launch's number from the same constant.

**3. Only rotated rows evict.** Rows that read one small input every launch are L2-resident in this bench by design, and `rmsnorm` ran 11 to 15% slower with an eviction queued ahead of it.

A row whose rotation rule gives one copy, such as `gemv_lm_head`, does evict: stage 5 validated the timer on those rows as shipped, and the read removes what setup left of the copy's end. Each launch then reads far more than L2 before it returns to a byte.

**4. One eviction buffer per run, allocated at the start.** A row that fills memory then cannot leave its own series without one. If the allocation fails the run ends with an error, because every rotated row needs it.

## Tried and dropped

- **One untimed rotation in place of the eviction** (stage 3): what setup wrote still showed, +2.7% on `gemv_expert_down` and +7.0% on inkling's `gemv_o_proj`.
- **Larger rotations** (stage 4): at 12 x L2 the MXFP8 shared rows were still 4 to 5% faster after a rotation than on copies unseen since an eviction, and some rows slowed as their allocation grew (`gemv_qkv_proj` 80 to 98 us).

## Risks

- A row's single series can still read high now and then (mean +19.7% on Qwen3-30B-A3B's `moe_router` in stage 5, cause unknown). One `--bench` time of a short row is weak evidence.
- Two effects are unexplained: why the MXFP8 shared rows run faster right after a rotation, and why some rows slow with a larger allocation. Neither changes which timer is right for decode, where gigabytes are read between two reads of a weight.
