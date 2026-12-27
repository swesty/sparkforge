## Design

**Split by reads, in output order.** The gathered bytes are planar: every row's weight, then every row's scale. Numbering the reads in that order makes any run of reads own one contiguous piece of the output, so each thread gets a disjoint `&mut` slice and no copy or lock is needed. Runs are whole batches of the queue depth.

**One ring per thread.** Each thread uses the existing bounded reader unchanged: same staging limit, same shard checks around each batch, same handling of a failed wait. *Alternative:* one ring with a sliding window. Not measured; the thread sweep already reaches a plateau, and a warm gather is limited by one core's page copies (337 to 366 ms on one thread, 37 to 40 ms on 16), which a single ring would keep.

**12 threads for a chunk.** Cold 16K gathers, three rounds each: 1 thread 1,327 to 1,370 ms, 2: 872 to 1,028, 4: 549 to 554, 8: 380 to 384, 12: 346 to 363, 16: 349 to 352. 16 is no faster than 12, and 12 leaves 8 of GB10's 20 cores free. Source: sparkforge-probes `SHA-1361-flash-next-prefill/ple-threads.log`.

**Threads are started per gather.** A chunk gather lasts hundreds of milliseconds, so a standing pool would save nothing visible.

**Setup failures.** If ring N fails, the reader keeps the N - 1 it has and reports why. With none, it reads serially, as before.
