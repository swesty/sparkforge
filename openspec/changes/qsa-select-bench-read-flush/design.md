## Context

`time_us` averages over 543 launches at 2,051 tokens and 36 at 32K. Setup copies the keys and output slots to the GPU just before the eviction, so L2 is full of dirty lines whether or not the eviction adds more: skipping the flush showed the same slow start as the write flush.

## Decisions

- **Read with a kernel, not a copy.** A device copy also writes its destination, which leaves dirty lines again.
- **Read memory that is not written first.** `alloc_zeros` would put the dirty lines back. The buffer is allocated uninitialised, and its contents don't matter.
- **Compile the kernel in the bench, not in the generated module.** It is a measuring tool, not a kernel of the model, so it stays out of the manifest and the cache key. It is compiled only with `--bench`.
- **Read 3 x L2 once.** Reading it twice gave the same time.

## Risks

- A compiler could drop a read whose result is unused. The kernel stores its accumulator on one value of it, so the loads stay.
