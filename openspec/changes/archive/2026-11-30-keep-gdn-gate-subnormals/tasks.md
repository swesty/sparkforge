## 1. Kernel

- [x] 1.1 Widen a and dt_bias from their BF16 bits and form the halves and the two-sum with IEEE PTX (`mul.rn.f32`, `add.rn.f32`, `sub.rn.f32`), and test the low part's sign by its bits.
- [x] 1.2 Source checks for the IEEE helpers and the bit tests, and f32-model checks at a = ±20 with dt_bias = ±2^-126, ±2^-130 and ±2^-133 (BF16 values whose halves are subnormal).

## 2. GB10

- [x] 2.1 The generated module's PTX for the gate has no `.ftz` on the halves, the two-sum or the side test, and `verify --bench` passes within the 35 µs bar.
