# Tasks

## 1. Config, plan and weights

- [x] 1.1 Add `configs/qwen3.8-flash-next-dflash2.json` (the checkpoint's config) and a drafter spec parsed from it, with the refusals of "The drafter's shape comes from its own config" and "A drafter must fit its target"; `cargo test` covers each refusal message
- [x] 1.2 Plan the drafter for blocks of 2 to 8 rows and 1 to 7 drafts: GEMV widths and block shapes, context GEMMs, attention splits, bytes per pass; `cargo test` checks the byte total against 1,960 MB plus the window, every block's shared memory against the limit, and the draft-count refusals
- [x] 1.3 Open and check a drafter checkpoint (81 tensors, BF16, no extras), pack the fused matrices, and admit its memory; `cargo test` covers a missing, misshapen and extra tensor on a small fixture

## 2. Reference values

- [x] 2.1 Write the f64 reference of the context path, the block pass and the selector; `cargo test` checks the convolution's first row, the window edge and tie order on hand-computed cases
- [x] 2.2 Write the recording script in sparkforge-probes `SHA-884-dflash2-reference/` (vLLM's functions on the CPU, lane image, no GPU, `.safetensors` only) and record 8 blocks at 5 and 8 rows; done when a second run gives identical files and the f64 reference agrees with them within the stated tolerance

## 3. Kernels, each checked by `verify --drafter` against f64 on spark-5

- [x] 3.1 Add `verify --drafter <config>` with coverage of unchecked kernels, and the drafter's GEMVs at every block size; all rows pass
- [x] 3.2 Generate the tap, the context norm, and the context norm + rotate + append kernel over the ring; checks cover a wrapped ring and rejected positions being overwritten
- [x] 3.3 Generate the two convolution kernels with their fused residual and norm, and the block's embedding; checks cover row 0 and every BF16 rounding point
- [x] 3.4 Generate the block attention and its merge; checks cover an empty, short, full and wrapped window with NaN outside each row's range
- [x] 3.5 Generate the top-16, merge and selector kernels; checks compare ids exactly, ties included
- [x] 3.6 Generate the prompt-context GEMMs; the cache after 2,048 positions matches appending them in chunks within 1/64

## 4. The drafter as a whole

- [x] 4.1 Add the checked context and draft calls with fixed pointers and positions read on the device; `cargo test` covers each refusal, and `verify` shows a refused call launches nothing
- [x] 4.2 Extend `verify-weights` with a drafter: the recorded blocks on the real checkpoint, per layer and by draft; run it on spark-5 beside the lane, saved with `tools/save-run.sh`, within the limits of the spec's three recorded-output requirements

## 5. Timing

- [x] 5.1 Time each kernel and the whole pass as one captured graph at every block size with `--bench`
- [x] 5.2 Run `verify configs/qwen3.8-flash-next-nvfp4.json --drafter configs/qwen3.8-flash-next-dflash2.json --bench` on spark-5 with `tools/save-run.sh` (needs `gpu_shared: no` and `cpu_shared: no`); record host, CUDA version and the pass time in the PR, rerun the draft-count estimate with it, and stop for a decision if the 5-row pass takes more than 20 ms
- [x] 5.3 Build the `mma.sync` form of attention and time it against the CUDA-core one; done when the faster one ships at each block size and the playbook records both numbers
- [x] 5.4 Raise the bandwidth of `down`, `o_proj` and `fc` (193-205 GB/s against the head's 250), by timing other block shapes, with Nsight Compute if none helps; done when each change is kept or rejected on a measured time
- [x] 5.5 Score drafts with the target's 4-bit head where it has one: the pass binds its kernels, they wait for the kernel before them, and `verify --drafter --draft-head --bench` passes with the new pass times recorded

## 6. Documentation

- [x] 6.1 Add `knowledge/playbooks/dflash2-drafter.md` (bytes, measured times, vLLM's kernel as published work, open questions), its row in `knowledge/README.md` and in the planning skill's table, and the kernels in `docs/kernels.md`; `cargo test --test knowledge` and `cargo test --test kernel_planning_skill` pass

## Workflow follow-up

- Archive with `openspec archive add-dflash2-drafter` before the PR merges.
- Second change under the same ticket, after SHA-775 merges: taps in decode, verify and prefill, `generate --drafter`,
  the block-size and draft-count comparison, accepted tokens per round equal to vLLM's on the same prompts, and the plain / MTP / DFlash2 comparison the ticket asks for.
