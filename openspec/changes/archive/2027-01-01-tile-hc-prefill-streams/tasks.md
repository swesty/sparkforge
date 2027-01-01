## 1. Kernels

- [x] 1.1 `hc_prefill_combine_down`, `hc_prefill_up` and `hc_prefill_up_mx8` take either stream layout
- [x] 1.2 The one pass reads step-ordered weights; `hc_prefill_unpack` writes either order; `hc_prefill_repack` for BF16 storage
- [x] 1.3 Host calls refuse a tiled buffer without room for whole tiles, tiles with the exact kernels, and a one pass without the weight scratch

## 2. Engine

- [x] 2.1 The chunk plan marks tiled streams, sizes them in whole tiles and counts the weight scratch in both storages
- [x] 2.2 The chunk runner passes the layouts; drafter chunks keep the tapped streams in rows, and a tap on tiles is refused

## 3. Checks

- [x] 3.1 `verify` compares tiled mixers with the row mixer bit for bit at every length, with poison past the chunk, and times both
- [x] 3.2 Host tests for the plan, the kernels' arguments and the refusals
- [x] 3.3 Deliberately broken kernels (a wrong tile stride, a padded row written, weight rows out of order) fail `verify`

## 4. GB10 (spark-5)

- [x] 4.1 `verify --bench` passes at 4,096 and 16,384 tokens in both storages, and with `--hc-exact`
- [x] 4.2 The mixer, before and after, in alternating pairs with `gpu_shared: no` and `cpu_shared: no`
- [x] 4.3 The small-checkpoint chunk, MTP and DFlash2 tests pass, and a chunk leaves the same state bits as before in the fixed-order mode
- [x] 4.4 The cold time to the first token at 16,384 tokens, before and after (needs the vLLM lane stopped, which needs its own approval)

## 5. Close out

- [x] 5.1 Record counters, results and what was tried in `knowledge/playbooks/hyperconnection.md`, `docs/` and `README.md` (the capstone describes `main`, so it follows the merge)
- [ ] 5.2 `openspec archive tile-hc-prefill-streams`
