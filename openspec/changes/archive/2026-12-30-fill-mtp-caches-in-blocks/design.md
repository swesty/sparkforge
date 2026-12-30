# Design

## Context

MTP position p takes the token at p + 1 and the target's final streams at p. A P-token prompt has MTP positions 0..P - 2;
position P - 1 is row 0 of the first round's catch-up, which reads the target's streams there. The chunk runner already
leaves every position's final streams in one buffer (`StreamsOut`, 20,480 bytes a position).

## Decisions

### D1. Cut the layer after its last cache write

The layer's last cache write is `qsa_qk_norm_rope_kv_append`. A host test takes the full launch list, checks that no
launch after it (nor `qsa_index_select`) can write a cache, and that the round names no buffer of the prefill's rows. The
GPU check compares the four caches and the first round with the whole layer run one position at a time, bit for bit.

### D2. Blocks of 2,048 positions, after the whole prompt

A block needs about 91 KB of scratch a position, so 2,048 positions take under 200 MB, where 16,384 would take 1.5 GB. The
scratch is allocated after the chunk's own, larger memory is freed, so admission adds only what a block needs beyond
the chunk (`mtp_blocks::block_bytes`). Two stream buffers hold four values in turn: a kernel's output goes to the buffer
that its predecessor has finished reading.

### D3. The target's kernels on the MTP layer's data

The mixer (`hc_prefill_*`) and the cache writes (`qsa_prefill_prep`) are generated for shapes that the MTP layer shares.
Its mixer matrices stay BF16, which the kernels take beside the 12-bit form. It runs as a final mixer does, with no
injection: only the next mixer reads that, and the next mixer does not run. The plan refuses blocks when the attention
input's width is not the one the cache writes read.

The target's prompt runs `hc_prefill_combine_down`, which applies the norm factor after a BF16 rounding where decode
applies it before. The blocks do not: with it, on the small model, 2,176 of 65,536 cached keys differed from one position at a
time's where the exact kernels left 91 (106 once both mixers were in the plan), and the largest FP8 difference past a code step went from 0.0038 to 0.0062 of the
rms, against a limit of 0.01 that the exact kernels already reach on the real checkpoint. So a plan with blocks also
generates `hc_prefill_combine` and `hc_prefill_down`, for the blocks alone.

One GEMM serves both input projections, because both are hidden x hidden. It is planned for the larger call, `fc_hidden`
over four streams a position.

### D4. Close to per-token caches, not equal

A GEMM adds its products in another order than decode's GEMV, so a cache value can differ in its last bits, as the
target's own caches do after a chunk. The limit is the one a prompt chunk's first layer meets, whose inputs are also the
same to the bit: 0.01 of the rms over any 128 values in a row. An FP8 key or value may also move by one code step, since a
last-bit difference can round it to the next code. The reference is one position at a time from the same streams,
and the control is the same caches moved by one position. Greedy output does not depend on the MTP layer's caches; only
the drafts, and so the acceptance, can.

## Risks

- The drafts could change enough to lower acceptance. The same prompts are run before and after.
