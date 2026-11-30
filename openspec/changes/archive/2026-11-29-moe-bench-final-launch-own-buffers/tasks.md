## 1. Bench checks

- [x] 1.1 The BF16, F9 and composed paths give the final timed launch its own router and stage outputs, seeded with sentinels, and check them after timing.
- [x] 1.2 The per-set reruns seed the router outputs and check each set's routing bitwise.
- [x] 1.3 `moe::low_row` chooses the smallest power of two that meets the bound with exact comparisons.

## 2. Verification

- [x] 2.1 Host test: x = [1.0, 2^-42] with bound 1024 + 2^-42 gets -4096; bound 1024 gets -2048; bounds 2^-3 to 2^20 and their neighbours get the smallest sufficient power of two. It fails on the base revision.
- [x] 2.2 GB10: `verify --bench` passes on Flash Next, Qwen3-30B-A3B, its top-1 and 4-expert variants, the composed width-672 variant and Llama 3.1 8B. Suppressing only the final timed launch's F9 gate write, BF16 output write, composed output write or router logits write fails the row naming the set it ran; the first three pass on the base revision.
