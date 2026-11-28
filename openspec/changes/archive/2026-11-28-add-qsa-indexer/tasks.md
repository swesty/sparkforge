# Tasks

- [x] 1.1 Read b12x 1.5.0 `attention/qsa/reference.py`, `_contract.py`, `_score_cute.py` and vLLM `b12x_qsa.fast2.py`: compression, scoring, selection, cache dtype, RoPE
- [x] 1.2 Planner: `QsaIndexerPlan` (None for uncovered shapes); bf16 indexer key bytes in the hybrid budget; generation note
- [x] 1.3 CPU reference `qsa` (prep, compress, scores, select) with host tests
- [x] 1.4 Codegen: `qsa_index_prep` and `qsa_index_select` in place of the planned `qsa_indexer_score_topk`
- [x] 1.5 `verify`: prep against the reference; select at 1, 5, 2,051, 32K and 262K with planted ties, exact equality, repeat launch; DRAM-resident timing
- [x] 1.6 GB10 (spark-5): `verify --bench` for Flash Next; mutations (ties to the higher id, counter not reset) fail and the forced radix fallback stays exact
- [x] 1.7 `openspec validate add-qsa-indexer --strict`, archive, `verify.sh`
