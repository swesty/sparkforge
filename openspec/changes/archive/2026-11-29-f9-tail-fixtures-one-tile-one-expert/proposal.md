## Why

codex-review approved the F9 precision follow-ups with two gaps in `verify`'s F9 tail fixtures:

- The shared gate/up fixtures put inputs at x[32] and x[64], and the block required a hidden width of 128. The planner admits a `MixedFused` layer with hidden width 64 (one tile), so `verify` stopped on that layer before checking any tail.
- The routed fixtures cloned the whole routed operand set on the host (every placed expert), edited expert 0 and packed the whole clone before uploading expert 0 alone. The device held one expert, but the host held another copy of every placed expert (top-k of them: about 18.4 MB of gate/up and 9.2 MB of down for Flash Next).

## What Changes

- The shared fixtures take their tiny and large inputs from x[1] and x[2], each row's block 0 scale set for its single weight, so they fit one 64-wide hidden tile. The stated sums are unchanged.
- `fp4::Operands::expert` copies one expert's codes, scales and global scales. The routed fixtures are built from expert 0 alone, edited, packed and uploaded whole.

## Impact

- Specs: gpu-verification (MODIFIED).
- Code: `src/fp4.rs`, `src/verify.rs`, `tests/fp4.rs`.
- No kernel or plan changes.
