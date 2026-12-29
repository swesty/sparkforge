# Proposal

## Why

Speculative decoding asks `lm_head` for a token once per draft, and sparkforge reads the full-precision matrix each
time (955.5 MB in the lossless 12-bit form). In a traced MTP round of 76 ms, four such reads take 16.8 ms (SHA-775 at
`410a89b`, spark-5, sparkforge-probes `runs/2026-12-28-SHA-775-round-nsys`, `cpu_shared: yes`, so for planning only).
vLLM drafts with an NVFP4 copy of the matrix that it quantizes while loading.

## What Changes

- A plan option, `--draft-head`, adds a second `lm_head` in NVFP4 (`lm_head_draft`) beside the full-precision one, for
  one row and for each verify width. It is off by default, and without it every plan and generated source is unchanged.
- The loader can quantize the checkpoint's BF16 `lm_head` to NVFP4 while loading: one global scale for the matrix, one
  E4M3 scale per 16 values. It reads the copy back and compares it with the host quantizer.
- The kernels are the existing dense NVFP4 GEMV and its width variants, at this matrix's shape.
- `verify --draft-head` checks and times the kernels. `load-weights --draft-head` loads only the copy from a real
  checkpoint, reads all of it back, and runs the kernel on it against a CPU reference.

**Expected effect on GB10.** The copy reads 357.6 MB in place of 955.5 MB: about 1.4 ms a read at 250 GB/s against
3.8 to 4.2 ms (inference). That is about 11 ms of a 4-draft MTP round and about 2.4 ms of a DFlash2 draft pass. The
kernel's time is measured here with `verify --bench`; the effect on tok/s and on acceptance is measured by the changes
that use the copy (SHA-884, and the MTP round after SHA-775).

## Non-goals

- Changing the full-precision `lm_head`, or any kernel that decides an emitted token.
- Binding the copy in the decode engine or a drafter. SHA-884 and the MTP round do that.
- A tied head, a head the checkpoint already quantizes, or a model with no hybrid mixer: the option is refused.
- Drafting over a shortened vocabulary, and fusing `lm_head` with sampling.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`: the draft-head option, what it plans and what it leaves alone.
- `kernel-codegen`: the draft head's kernels and their place in the manifest.
- `weight-loading`: a BF16 matrix can load as an NVFP4 copy, quantized while loading.
- `gpu-verification`: the draft head is checked at its shape, and on the copy of a real checkpoint.

## Impact

- `src/plan.rs`, `src/codegen.rs`, `src/fp4.rs`, `src/repack.rs`, `src/load_plan.rs`, `src/main.rs`, `src/verify.rs`.
- Device memory: 357.6 MB more for a run that uses the copy. Host memory while loading: the same again.
- `docs/kernels.md`, `knowledge/playbooks/gemv-m1.md`, `knowledge/playbooks/gemv-m2-5.md`.
