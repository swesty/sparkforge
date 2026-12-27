## Why

Codex review cycles 4 and 5 of the SHA-1333 PR (swesty/sparkforge#171) left two follow-ups, filed as SHA-1362:

- **fp:5a59f2985120 (P2):** `route_files` checks each route path's type with `std::fs::metadata`, and `read_routes` then opens the path again with `std::fs::read`. If a route file is replaced by a named pipe between the two calls, the blocking open waits for a writer and `verify --moe-routes` hangs. The single-file read of the grouped MoE check (`verify` with `--moe-routes`, layer `ROUTE_LAYER`) opens its path the same way, without any type check.
- **fp:ae19d18adb8d (P3):** the archived `harden-moe-prefill-layer` design lists two kinds of selection that the f32 comparison in `ids_match_f64` newly rejects. A third exists: when the ids differ from the f64 routing, any expert whose own bound holds no f32 value fails the check, even one far from the cutoff. The spec has no scenario for it.

## What Changes

- Each route path's type is looked up first, and a path whose lookup finds anything but a regular file fails without being opened. A regular file is then opened without blocking (`O_NONBLOCK` on Unix), and the handle must be a regular file with the device and inode the lookup found, so a path swapped for a named pipe or for a different file after the lookup fails instead of blocking or being read. Two narrow races remain, accepted in `design.md`: a replacement inside the moment between lookup and open is opened once (read-only, non-blocking) before it is rejected, and a file deleted and recreated there with the same inode number is read. The bytes are read from that handle. A path that does not exist is still an absent layer, and any other lookup or open failure still fails naming the path.
- The directory read opens, reads and closes each layer's file before opening the next, so it holds one descriptor at a time.
- `read_routes` (the grouped MoE check's single-layer read) uses the same open, so a named pipe at that path fails too instead of blocking.
- The gpu-verification router requirement gains a scenario for an expert whose bound holds no f32 value.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `gpu-verification`: "The prefill router and top-k are checked against f64" (new scenario) and "The MoE prefill bench times the routes the table check read" (a path that is not a regular file is never opened, the opened file is checked to be the file looked up, opening never blocks, and one file is open at a time).

## Impact

- `src/moe_prefill.rs`: `read_route_dir`, `read_routes`; `route_files` is removed (`read_route_dir` was its only caller outside tests).
- `tests/moe_layer_prefill.rs`, `tests/moe_prefill.rs`: route-file tests.
- No kernel, timing or GPU-side change. The route bytes and the rows `verify --moe-routes` produces are unchanged.
