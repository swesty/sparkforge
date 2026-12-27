## ADDED Requirements

### Requirement: A chunk-sized PLE gather is split over reader threads
The disk PLE reader SHALL accept a thread count, and SHALL split a gather of more reads than its queue depth over at most that many threads, each with its own bounded ring. The output MUST NOT depend on the thread count. A gather of at most one batch SHALL run on the caller's thread. The gather MUST fail if any thread's read fails, and MUST NOT return before every thread has finished. Admission SHALL count the workspace of every ring, and the gather timing SHALL report the threads it ran on.

#### Scenario: Prefill chunk
- **WHEN** 1,000 out-of-order, repeated rows spanning every shard are gathered with 1, 2, 12 and 16 threads
- **THEN** each output matches the serial gather byte for byte

#### Scenario: One thread's read fails
- **WHEN** only the last read of a four-thread gather is invalid
- **THEN** the gather returns that read's error, and a later valid gather on the same reader succeeds

#### Scenario: Some rings cannot be set up
- **WHEN** setting up a later ring fails
- **THEN** the reader uses the rings it has and reports the reason

#### Scenario: A gather smaller than the reader
- **WHEN** a 12-thread reader of queue depth 256 gathers one token (32 reads), then 16 tokens (512 reads)
- **THEN** the timing reports 1 thread, then 2
