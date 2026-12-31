## 1. Code

- [x] 1.1 `ChunkRunner::set_combine`, atomic by default
- [x] 1.2 A repeat test on the small random model, and the same on the real checkpoint when it is given
- [x] 1.3 Time the ordered `down` with its combine in `verify --bench --moe-routes`

## 2. GB10 (spark-5)

- [x] 2.1 The small model repeats exactly in the ordered mode, in 3 processes
- [x] 2.2 Three unshared timing runs at 16,384 tokens

## 3. Close out

- [x] 3.1 Record the result in `README.md`, `docs/kernels.md` and the playbooks
- [x] 3.2 `openspec archive repeat-prompt-chunks-in-fixed-order`
