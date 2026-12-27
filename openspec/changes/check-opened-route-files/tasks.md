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

## 4. Codex review cycle 1 of PR #186

- [x] 4.1 fp:ef4e1203d884: look the path up first and fail a path that is not a regular file without opening it; open a regular file with `O_NONBLOCK` and fail unless the handle is a regular file with the lookup's device and inode
- [x] 4.2 fp:f803fa072aec: `read_route_dir` opens, reads and closes each layer before the next; remove `route_files`
- [x] 4.3 fp:3d6c66a35b6a: replace the handle-only swap test with a unit test of the production open on a path replaced after its lookup (by another regular file, and by a named pipe, on a thread with a deadline)
- [x] 4.4 New tests: a named pipe with a writer waiting is rejected while the writer still waits (no read opened it); 48 layers read in a child process whose descriptor limit is 8 above the descriptors it holds
- [x] 4.5 Mutation checks: removing the lookup's type check, holding every descriptor, removing the device and inode check, and removing `O_NONBLOCK` each fail the test meant to catch it
- [ ] 4.6 `cargo test` and clippy on the host; on spark-5, the route tests and `verify --moe-routes` rerun and saved with `save-run.sh`
