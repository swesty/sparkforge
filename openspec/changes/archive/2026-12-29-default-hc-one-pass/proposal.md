# Proposal

## Why

The one-pass mixer kernel, `hc_prefill_combine_down`, saves about 0.14 s of a 16,384-token prompt. It stayed off because it
applies the norm factor after a BF16 rounding, where decode applies it before. It has now passed the accuracy rule that was
fixed before the runs (SHA-1430). Drop in right answers against the exact kernels, with the one-sided 95% upper bound:

- GSM8K, 1,319 questions: 0.30 points, at most 0.94. The limit was 1.5.
- 500 prompts of 8,800 to 33,400 tokens: -2.00 points, at most 1.06. The limit was 3.0.

## What Changes

- **Planning:** the mixer prefill plan uses the one pass wherever a block has the shared memory for it, and the exact kernels
  with a note where it does not.
- **CLI:** `--hc-exact` on `plan`, `emit`, `verify` and `generate` asks for the exact kernels. **BREAKING:** `--hc-one-pass`
  is gone.
- **Codegen:** no kernel changes. The default's files are the ones `--hc-one-pass` generated, and `--hc-exact` generates the
  former default's, byte for byte.

## Non-goals

- Changing either version's kernels, or removing the exact ones: they are the fallback and the reference to compare with.
- Decode, which keeps its rounding.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `kernel-planning`: which mixer version a plan holds.
- `kernel-codegen`: which version has decode's rounding points.
- `gpu-runtime`, `gpu-verification`: the option's new name and meaning.

## Impact

- `src/plan.rs`, `src/main.rs`, host tests, `README.md`, `docs/`, `knowledge/playbooks/hyperconnection.md`.
