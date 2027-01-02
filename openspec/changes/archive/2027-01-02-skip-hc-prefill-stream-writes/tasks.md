## 1. Kernels

- [x] 1.1 Two more forms of `hc_prefill_combine_down`: one that stores no streams, one that adds a held block output before the pending one
- [x] 1.2 `hc_prefill_up` and `hc_prefill_up_mx8` can add a pending block output to the streams they read
- [x] 1.3 Host calls refuse the exact kernels without room for the streams or with a held output, and a held output without a pending one

## 2. Engine

- [x] 2.1 The chunk plan says which mixers hold, keeps their inputs for the next mixer, and places values by bytes times lifetime
- [x] 2.2 The chunk runner binds held outputs; tapped layers store their streams

## 3. Checks

- [x] 3.1 `verify` compares two mixers that store once with two that store twice, bit for bit at every length, and times both
- [x] 3.2 Host tests for the plan, the arena, the kernels' arguments and the refusals
- [x] 3.3 Deliberately broken kernels (an output left out, not rounded, added in the other order, with the wrong gate) fail `verify`

## 4. GB10 (spark-5)

- [x] 4.1 `verify --bench` passes at 4,096 tokens in both storages and with `--hc-exact`, and at 16,384 with the default storage; at 16,384 in BF16 storage and with `--hc-exact` the mixers' checks pass
- [x] 4.2 A layer's two mixers against `main`'s, in five alternating pairs with `gpu_shared: no` and `cpu_shared: no`
- [x] 4.3 The small-checkpoint chunk, MTP and DFlash2 tests pass, and a chunk leaves the same state bits as before in the fixed-order mode
- [x] 4.4 The cold time to the first token at 16,384 tokens, before and after (needs the vLLM lane stopped, which needs its own approval)

## 5. Close out

- [x] 5.1 Record the results and what was tried in `knowledge/playbooks/hyperconnection.md`, `docs/` and `README.md` (the capstone describes `main`, so it follows the merge)
- [x] 5.2 `openspec archive skip-hc-prefill-stream-writes`
