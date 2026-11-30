## Why

SHA-792 measured a lower cold five-token gather latency with buffered io_uring than with a pool of blocking pread workers on GB10.

## What Changes

- Batch disk-backed PLE row reads through a reusable Linux io_uring reader.
- Keep serial reads available and report the selected backend in the gather timing.
- Allow timing the gather without loading the model onto the GPU.

## Capabilities

### Modified Capabilities

- `weight-loading`

## Impact

The hybrid checkpoint loader, PLE gather API, and CUDA gather timing.
