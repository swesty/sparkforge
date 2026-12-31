## 1. Engine

- [x] 1.1 Generate `ple_prefill_rows` with the input prefill kernels when the PLE table is NVFP4 with an EOS and a shard count
- [x] 1.2 Launch it in the chunk runner's PLE stage once the runner is given the resident table, and skip the host gather
- [x] 1.3 `generate --ple resident` without `--mtp`: admission with the table resident and one decode step's host gather, the refusal naming the sizes, the mode in the load and time-to-first-token lines
- [x] 1.4 `--mtp` prompt chunks copy their rows on the device; their admission drops the chunk's host gather

## 2. Checks

- [x] 2.1 Host tests: the manifest entry and its arguments, the planned fallback, `check_rows`, the PLE mode choice
- [x] 2.2 `verify` compares `ple_prefill_rows` with the host hash and layout, with a bench row for a whole chunk
- [x] 2.3 `cargo run --release --features cuda -- verify configs/qwen3.8-flash-next-nvfp4.json --bench` on spark-5: the new row passes
- [x] 2.4 Cold 16K prose prompt with `--ple disk` and `--ple resident`: time to first token, load time and `MemAvailable`, from runs with `gpu_shared: no` and `cpu_shared: no`; output tokens agree as far as repeated runs of one mode do

## 3. Docs and close out

- [x] 3.1 `docs/performance.md` names the PLE mode of each time to first token; `knowledge/playbooks/ple.md` records the result and the disk-mode overlap decision
- [x] 3.2 `openspec archive offer-resident-ple-for-generate`, then `openspec validate --all --strict` passes

Runs (sparkforge-probes `runs/`, spark-5, `7d9d957`): `2026-12-31-SHA-1458-verify-bench` (the `ple_prefill_rows` row
passes, 144.1 µs at 16,384 tokens) and `2026-12-31-SHA-1458-prose-{disk,resident}-{1,2,3}`.
