## Context

`verify --moe-routes <dir>` reads the 48 Flash Next route files (`l00.bin`..`l47.bin`). After SHA-1333, `route_files` looks each path up with `std::fs::metadata` and keeps only regular files, then `read_route_dir` reads each kept path with `read_routes`, which calls `std::fs::read`. Opening a named pipe for reading blocks until a writer appears. The check and the open are separate system calls on a path, so the check says nothing about what the open finds.

## Goals / Non-Goals

**Goals:** for every route-file read, no open of a path that is not a regular file, no open that can block, the bytes read from the file whose type was checked, and one descriptor held at a time.

**Non-Goals:** following or refusing symlinks differently. A symlink to a regular file stays a valid route file, and a dangling symlink stays an absent layer. Guarding against a regular file whose contents change while it is read is also out of scope: the bytes are parsed and checked once, and the bench uses those bytes.

## Decisions

**1. Look up, open without blocking, then check the handle is the file looked up.** A helper first calls `std::fs::metadata` on the path (following symlinks). `NotFound` means the layer is absent. Any other error fails with "looking up route file {path}". A path that is not a regular file fails with "route file {path} exists but is not a regular file ({type:?})" and is never opened: opening a device runs its driver's open, which can have effects of its own (codex-review cycle 1 of PR #186, fp:ef4e1203d884, named an idle hardware watchdog, which an open arms). Only then is the path opened read-only with `O_NONBLOCK` on Unix (as `weights::open_lock` and the shard opens already do), and `File::metadata` (fstat) on the handle must show a regular file with the device and inode the lookup found; otherwise the read fails with "route file {path} changed between its lookup and its open". The bytes are read from the same handle. `O_NONBLOCK` makes the open of a pipe swapped in after the lookup return at once, and has no effect on reads of a regular file.

  Alternative considered: open first and check the handle (cycle 0 of this change). It leaves no window, but it opens whatever the path names, devices included. Alternative considered: on Linux, an `O_PATH` handle, fstat on it, then reopening it through `/proc/self/fd/N`. That never opens a device even under a race, but it needs procfs, has no macOS equivalent, and adds a second code path. The lookup-first order opens a device only if the path is swapped for one in the moment between the lookup and the open, which needs someone already able to write the route directory; on this single-operator host that is an accepted risk.

**2. Open, read and close one file at a time.** `read_route_dir` walks the layers in order, and for each present one opens it, reads and parses it, and drops the handle before opening the next. So it holds one route descriptor at a time, whatever the process's descriptor limit or the descriptors it already holds (codex-review fp:f803fa072aec). The routes it returns are the bytes it read, so the table check and the bench still share one read. `route_files`, which returned every handle at once, is removed. Alternative considered (cycle 0): discovery returning 48 open handles. It needs a free descriptor per layer at once, so it was rejected.

**3. `read_routes` uses the same open.** The grouped MoE check reads one route file by path. It now goes through the same helper, so a named pipe or a directory there fails with the same message instead of blocking or failing with an OS read error.

**4. The third rejection case is a scenario, not a code change.** When the device's ids differ from the f64 routing, `ids_match_f64` first refuses any expert whose interval `[lo, hi]` holds no f32 value. A device logit must be an f32 within the expert's bound, so such a bound cannot describe the device's arithmetic, and refusing it is correct. The new scenario uses codex's example: logits 0, 1 and -4 - 2^-22, bounds 2, 0.25 and 0, the device selecting expert 0. f32 values near 4 are 2^-21 apart, so -4 - 2^-22 lies halfway between two of them and a zero bound holds none.

## Risks / Trade-offs

- **Platform:** the non-blocking open is Unix-only, like the existing opens in `weights.rs` and `gate.rs`. sparkforge runs only on the DGX Spark (Linux) and builds on macOS. Both are Unix.
- **Lookup-to-open race:** a path swapped for a device between the lookup and the open would see one open before the handle check rejects it. See decision 1.
- **Inode reuse:** the same-file check compares device and inode. If the file found is deleted after the lookup and a new regular file created at the path, the new file can get the freed inode number (Linux reuses one at once) and pass. What is read is then still a regular file, never a pipe or a device; the type guarantee holds. The unit test moves the original aside instead of deleting it, so its inode stays in use.
- **What still blocks:** none of the route reads. A regular file on a hung network filesystem could still block in `read`, which `O_NONBLOCK` does not change for regular files. The route files live on local disk.
