## 1. Implementation

- [x] 1.1 Split gathers over per-thread rings in `PleReader`, with the workspace counted per ring.
- [x] 1.2 Add `--gather-threads` to `load-weights` and report the threads in use.

## 2. Verification

- [x] 2.1 `cargo test` compares threaded and serial bytes around the batch and thread boundaries, and checks an error on the last thread alone. Run it on Linux with `SPARKFORGE_TEST_REQUIRE_IO_URING=1`.
- [x] 2.2 Time the cold 16,384-token gather on spark-5 with 1 and 12 threads. Eight cold gathers each, page cache dropped and checked before every process, beside the vLLM lane: 1,368 to 2,484 ms with one thread, 351 to 381 ms with 12 (sparkforge-probes `runs/2026-12-27-SHA-1361-ple-gather-16k-t1` and `-t12`, `SHA-1361-flash-next-prefill/ple-gather-threads.log`).
