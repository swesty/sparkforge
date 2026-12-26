## 1. Bench

- [x] 1.1 `time_us_rotated` evicts L2 with a read, synchronizes, runs the warm-ups and times launches numbered from `WARMUPS`. Every `--bench` row that rotates copies uses it, and the others keep `time_us`.
- [x] 1.2 The eviction buffer is allocated once per `--bench` run and shared by every row.
- [x] 1.3 Benches that check their final timed launch or index distinct expert ids count the warm-ups in the numbering.

## 2. Verification

- [x] 2.1 GB10: in paired trials over four configs, setup writes no longer move any rotated row, and the old timer still shows its error.
- [ ] 2.2 GB10: `verify --bench` at the committed tree passes on the Flash Next, Llama 3.1 8B, Qwen3-30B-A3B and Inkling 2 Mini configs.

## 3. Knowledge pack

- [x] 3.1 `knowledge/bench-timing.md`: every timed row as measured or not exposed, each row's old error and new time, and the past decisions checked against it.
- [x] 3.2 Playbooks and `docs/` mark the affected times stale and point to that page.
