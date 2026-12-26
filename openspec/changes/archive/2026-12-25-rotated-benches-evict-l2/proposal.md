## Why

`verify --bench` rows that rotate through weight or state copies are meant to time reads from DRAM, but setup writes those copies just before the timing, and some of them are still in L2 when the timed launches run. The warm-up launches also read copies 0 to 2, which the first timed launches read again. In paired trials on spark-5 (sparkforge-probes `SHA-1341-bench-warmup`, stage 5), rewriting a row's copies and then timing it the old way reads low by 10.7% on `gemv_shared_gate_up`, 8.8% on `gemv_shared_down`, and 8.5 to 10.1% on the `gemv_router` and `gemv_expert_down` rows of the BF16 MoE configs. `gdn_recurrence`, which updates its states in place, reads low by 7 to 8% from the warm-ups. Rows that read more than about 40 MB per launch move by 4% or less.

## What Changes

- A rotated row evicts L2 by reading 3 x L2 of other memory, waits for that read, and only then runs its warm-ups. The timed launches carry on the warm-ups' numbering, so none reads a copy a warm-up just read.
- The eviction buffer is allocated once per `--bench` run.
- Rows that reread one small input every launch, and rows without a rotation rule such as attention, keep their timing: an eviction queued right ahead of `rmsnorm` slowed it by 11 to 15%.
- Times from before the change are marked stale in `knowledge/` and `docs/`, with each row's error and its new time.

Expected effect: short rotated rows report up to about 13% more time, and long ones about the same. No kernel changes, so decode and prefill do not get faster or slower. Measured with `verify --bench` and the paired trials on spark-5.

## Non-goals

- Changing any generated kernel.
- Changing the PDL-chained rows, which already replay whole rotations untimed first.
- Slower launches after an idle gap, probably from the GPU clock, which make long rows read 1.5 to 5% high (SHA-1321 will record the clock).
- The select bench's own eviction and its out-of-memory handling (SHA-1319, SHA-1339).

## Impact

- Specs: gpu-verification (ADDED requirement).
- Code: `src/verify.rs`, `src/verify/moe_layer_prefill.rs`, `src/verify/moe_prefill.rs`.
- Docs: `knowledge/bench-timing.md` (new), the playbooks, `docs/kernels.md`, `docs/performance.md`.
