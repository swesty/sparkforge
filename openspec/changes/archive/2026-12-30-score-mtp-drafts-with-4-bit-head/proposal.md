# Proposal

## Why

`generate --mtp 4` reads the full `lm_head` (955.5 MB in the lossless 12-bit form) once per draft. In a traced round of
73.3 ms the four reads take 16.28 ms, 22.2% (sparkforge-probes `SHA-775-mtp/round-shares.txt`; other CPU work was
running, so for planning only). A 4-bit copy of the matrix and its kernel exist since `add-draft-lm-head` and read in
1.485 ms at one row (measured), but no MTP draft uses them.

## What Changes

- The MTP layer's drafts are scored with `gemv_lm_head_draft` on the 4-bit copy. The verify pass, the plain step and the
  first token keep the full head, so every emitted token is still the full head's choice.
- `generate --mtp-draft-head on|off`, on by default. `off` gives the launches and the loaded bytes of today. A model that
  cannot have the copy uses the full head, and the run says why.
- The decode load can hold the copy beside the full head in either of its forms, counted in admission.
- `verify`'s check of the MTP layer holds the draft's scores to the copy's own product when the plan has the copy.
- The report says which head scored the drafts.

**Expected effect on GB10.** About 10 ms less per round of 4 drafts, about 50 tok/s from 42.7 (inference). Some drafts
may be rejected that the full head would have got right: vLLM lost about 1% of its accepted tokens with 3 drafts
(published, vLLM PR 67236). The change measures both.

## Non-goals

- New kernels, or other uses of the copy. The DFlash2 drafter already plans with it.
- Skipping the head on MTP prefill passes that need no draft.
- The speed of the verify pass.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `speculative-decoding`: which head scores drafts, the option, and the report.
- `weight-loading`: `--mtp` adds the copy to the load.
- `gpu-verification`: the MTP layer's check with the copy, and the benchmark of both heads.

## Impact

- `src/engine/mtp.rs`, `src/engine/weights.rs`, `src/speculation.rs`, `src/main.rs`, `src/verify/mtp_layer.rs`.
- Device memory: 357.6 MB more with `--mtp` on Flash Next. Host memory while loading: the same again. Loading quantizes the
  matrix, which takes time the change measures.
- README, `docs/performance.md`, `docs/kernels.md`, the GEMV playbooks.
