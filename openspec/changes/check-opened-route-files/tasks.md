## 1. Route files are opened once and checked on the handle

- [x] 1.1 Add a helper in `src/moe_prefill.rs` that opens a route path read-only with `O_NONBLOCK` (Unix), returns `None` for not found, fails "looking up route file {path}" for other open errors, and fails "route file {path} exists but is not a regular file ({type:?})" when the handle is not a regular file
- [x] 1.2 `route_files` returns `(layer, path, File)` from that helper; `read_route_dir` reads and parses the bytes from those handles
- [x] 1.3 `read_routes` reads through the same helper, failing when the path is absent

## 2. Tests

- [x] 2.1 Update `route_files_lists_only_the_present_layers_in_order` and the lookup test for the new return type; the existing self-symlink, named pipe, directory and dangling-symlink cases keep their messages
- [x] 2.2 New test: a path replaced by a named pipe after `route_files` returns still reads the original bytes through the returned handle
- [x] 2.3 New test: `read_routes` on a named pipe with no writer fails promptly naming the path, run on a thread with a timeout so a blocking open fails the test instead of hanging it
- [x] 2.4 New host test for the third rejection case: logits [0, 1, -4 - 2^-22], bounds [2, 0.25, 0], ids [0] fail with "no f32 logit lies within expert 2's bound"

## 3. Verification

- [x] 3.1 `cargo test` and clippy on the host (clippy count no higher than main's)
- [x] 3.2 `openspec validate check-opened-route-files --strict`
- [x] 3.3 On spark-5: `verify configs/qwen3.8-flash-next-nvfp4.json --moe-routes <routes>` exits 0 with the same rows as before (185 passing), saved with `save-run.sh`
