## 1. Helper

- [x] 1.1 `moe::low_row` clamps its log2 estimate to [0, 127] and stops the step up at 2^127, so both loops end on every finite input.

## 2. Verification

- [x] 2.1 Host test: x = [1.0] with bound f64::MAX, x = [0.5] with bound 2^1022, and x = [1.0] with bound 2^1022 (1 + 2^-52) each return an error within 10 s; on the base revision each hangs. The near-power-of-two and 2^128 refusal tests still pass.
- [x] 2.2 Every positive finite BF16 x against 40 bounds spread over the f64 range matches a brute-force search for the smallest sufficient power of two up to 2^127.
