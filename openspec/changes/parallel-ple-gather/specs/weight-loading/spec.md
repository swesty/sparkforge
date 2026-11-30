## ADDED Requirements

### Requirement: Disk-backed PLE rows can be gathered in parallel
The engine SHALL offer a bounded batched reader for disk-backed PLE on Linux. It SHALL preserve the serial gather's byte layout and checkpoint version checks. If io_uring setup is unavailable it SHALL use serial reads and report the backend when timing.

#### Scenario: Rows span shards and repeat
- **WHEN** a gather includes out-of-order and repeated rows from multiple shards
- **THEN** the parallel output matches serial output byte for byte

#### Scenario: Invalid checkpoint read
- **WHEN** a requested range is invalid, a read is incomplete, or a touched shard no longer matches the opened checkpoint
- **THEN** the gather returns an error
