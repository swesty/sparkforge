## 1. Changes

- [x] 1.1 Per-launch output slots in the QSA select bench, each checked after timing.
- [x] 1.2 `qsa_select_smem_bytes` in u128.

## 2. Verification

- [x] 2.1 Host test: `qsa_select_smem_bytes(2^31, 2^31, 512)` is 2^64 + 37,908 B in debug and release, over the limit.
- [x] 2.2 GB10: `verify --bench` passes for Flash Next and its 4-, 8- and 12-position variants; a final timed launch that writes elsewhere fails every select row, and passes on main.
