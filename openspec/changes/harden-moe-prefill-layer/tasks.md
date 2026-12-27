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

## 4. Review cycle 1 (PR #171)

- [x] 4.1 `ids_match_f64` routes the f64 logits with -0 equal to +0 (fp:65087a3a3e52) and compares the f32 ends of each interval, refusing an interval that holds no f32 (fp:56f2c6c795f6).
- [x] 4.2 `read_route_dir` reads the route files once; the table check and the bench take its routes (fp:16557e21750a).
- [x] 4.3 The closed-gate scenario holds for a finite shared output (fp:1c0fbcce5392).
- [x] 4.4 Host: signed zeros in both id orders, ends between two f32 values, an interval with no f32, ends past f32::MAX; a route file replaced after the read.
- [x] 4.5 `cargo test`, `openspec validate --strict` and the GB10 checks of 3.2 pass again.

## 5. Review cycle 2 (PR #171)

- [x] 5.1 The f32 interval ends come from the exact sums l64 ± bound, using TwoSum's rounding error (fp:1d43ee683c60).
- [x] 5.2 `route_files` fails on a lookup error other than not found, naming the path (fp:e5c8204401aa).
- [x] 5.3 Host: an upper and a lower end whose f64 sum rounds onto an f32 value, each against the exact bound; a self-referencing symlink beside a readable layer fails, a dangling one is absent.
- [x] 5.4 `cargo test`, `openspec validate --strict` and the GB10 checks of 3.2 pass again.

## 6. Review cycle 3 (PR #171)

- [x] 6.1 `route_files` fails on a path that exists but is not a regular file, naming it (fp:2fe53df1e03d).
- [x] 6.2 design.md's risk names both classes the f32 ends newly reject: touching ends, and f64 overlaps holding no f32 (fp:bc25bad1b82d).
- [x] 6.3 Host: a named pipe and a directory beside a readable layer fail; an f64 overlap with no f32 in it is refused.
- [x] 6.4 `cargo test`, `openspec validate --strict` and the GB10 checks of 3.2 pass again.
