## 1. Checks

- [x] 1.1 `GroupedLayer` records whether `read_back` read its scales; `check_allocations` refuses a layer that was not read back (fp:bf4562fcc5bc).
- [x] 1.2 `DeviceRoutes::invalidate` marks the table unbuilt before writing and is `pub(crate)`; `download` refuses an unbuilt table (fp:3134d3edbb6d).
- [x] 1.3 `ids_match_f64` applies the lower-id tie rule where interval ends touch, and requires finite interval ends when the selections differ (fp:16a90adc4436).
- [x] 1.4 `inter_stage` counts a block with scale byte 0 and a nonzero magnitude code as bad (fp:c1a8b5550875).
- [x] 1.5 The bench and the table check share one route-file list; `BenchSums::new` fails on zero layers (fp:7a8c23bab7ea).

## 2. Tests

- [x] 2.1 Host: touching intervals in both id orders, zero-width equal intervals, and nonfinite ends.
- [x] 2.2 Host: 16 zero activations with codes 0x77 under scale 0 fail; zero codes under scale 0 pass.
- [x] 2.3 Host: `BenchSums::new` with no layers fails.
- [x] 2.4 GB10: a device layer with true sizes and addresses but fabricated scale reads fails before the router launches.
- [x] 2.5 GB10: an invalidated table fails `download` and `Grouped::bind` until a rebuild, and works after one.

## 3. Verification

- [x] 3.1 `cargo test` and `openspec validate --strict` pass, and `cargo clippy` adds no finding to main's.
- [x] 3.2 GB10: the MoE-layer prefill GPU tests and `verify --moe-routes` pass on spark-5.
