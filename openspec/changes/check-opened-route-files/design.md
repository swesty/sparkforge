## Context

`verify --moe-routes <dir>` reads the 48 Flash Next route files (`l00.bin`..`l47.bin`). After SHA-1333, `route_files` looks each path up with `std::fs::metadata` and keeps only regular files, then `read_route_dir` reads each kept path with `read_routes`, which calls `std::fs::read`. Opening a named pipe for reading blocks until a writer appears. The check and the open are separate system calls on a path, so the check says nothing about what the open finds.

## Goals / Non-Goals

**Goals:** no gap between the type check and the read, and no open that can block, for every route-file read.

**Non-Goals:** following or refusing symlinks differently. A symlink to a regular file stays a valid route file, and a dangling symlink stays an absent layer. Guarding against a regular file whose contents change while it is read is also out of scope: the bytes are parsed and checked once, and the bench uses those bytes.

## Decisions

**1. Open, then check the handle.** A helper opens the path read-only with `O_NONBLOCK` on Unix (as `weights::open_lock` and the shard opens already do) and calls `File::metadata` (fstat) on the handle. `NotFound` from the open means the layer is absent. Any other open error fails with "looking up route file {path}". A handle that is not a regular file fails with "route file {path} exists but is not a regular file ({type:?})". The bytes are read from the same handle. `O_NONBLOCK` makes the open of a pipe with no writer return at once, and has no effect on reads of a regular file.

**2. Discovery returns open files.** `route_files` returns `(layer, path, File)` instead of `(layer, path)`, so the files `read_route_dir` reads are the ones the type check saw. Keeping 48 descriptors open for the length of one read is well under any descriptor limit. Alternative considered: keep `route_files` returning paths and re-check in `read_routes`. That leaves discovery's check on a path that later opens differently, so it was rejected.

**3. `read_routes` uses the same open.** The grouped MoE check reads one route file by path. It now goes through the same helper, so a named pipe or a directory there fails with the same message instead of blocking or failing with an OS read error.

**4. The third rejection case is a scenario, not a code change.** When the device's ids differ from the f64 routing, `ids_match_f64` first refuses any expert whose interval `[lo, hi]` holds no f32 value. A device logit must be an f32 within the expert's bound, so such a bound cannot describe the device's arithmetic, and refusing it is correct. The new scenario uses codex's example: logits 0, 1 and -4 - 2^-22, bounds 2, 0.25 and 0, the device selecting expert 0. f32 values near 4 are 2^-21 apart, so -4 - 2^-22 lies halfway between two of them and a zero bound holds none.

## Risks / Trade-offs

- **Platform:** the non-blocking open is Unix-only, like the existing opens in `weights.rs` and `gate.rs`. sparkforge runs only on the DGX Spark (Linux) and builds on macOS. Both are Unix.
- **What still blocks:** none of the route reads. A regular file on a hung network filesystem could still block in `read`, which `O_NONBLOCK` does not change for regular files. The route files live on local disk.
