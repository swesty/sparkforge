## Why

Codex review cycles 4 and 5 of the SHA-1333 PR (swesty/sparkforge#171) left two follow-ups, filed as SHA-1362:

- **fp:5a59f2985120 (P2):** `route_files` checks each route path's type with `std::fs::metadata`, and `read_routes` then opens the path again with `std::fs::read`. If a route file is replaced by a named pipe between the two calls, the blocking open waits for a writer and `verify --moe-routes` hangs. The single-file read of the grouped MoE check (`verify` with `--moe-routes`, layer `ROUTE_LAYER`) opens its path the same way, without any type check.
- **fp:ae19d18adb8d (P3):** the archived `harden-moe-prefill-layer` design lists two kinds of selection that the f32 comparison in `ids_match_f64` newly rejects. A third exists: when the ids differ from the f64 routing, any expert whose own bound holds no f32 value fails the check, even one far from the cutoff. The spec has no scenario for it.

## What Changes

- Route files are opened once, without blocking (`O_NONBLOCK` on Unix), and the open handle's type is checked and read. Discovery and opening are one step, so there is no window in which a checked path can be swapped. A path that does not exist is still an absent layer, and a path that is not a regular file, or any other open failure, still fails naming the path.
- `read_routes` (the grouped MoE check's single-layer read) uses the same open, so a named pipe at that path fails too instead of blocking.
- The gpu-verification router requirement gains a scenario for an expert whose bound holds no f32 value.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `gpu-verification`: "The prefill router and top-k are checked against f64" (new scenario) and "The MoE prefill bench times the routes the table check read" (the type is checked on the opened file, and opening never blocks).

## Impact

- `src/moe_prefill.rs`: `route_files`, `read_route_dir`, `read_routes`.
- `tests/moe_layer_prefill.rs`, `tests/moe_prefill.rs`: route-file tests.
- No kernel, timing or GPU-side change. The route bytes and the rows `verify --moe-routes` produces are unchanged.
