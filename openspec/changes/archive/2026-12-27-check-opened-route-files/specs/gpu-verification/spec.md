## MODIFIED Requirements

### Requirement: The prefill router and top-k are checked against f64

`verify` SHALL check the prefill router on random BF16 inputs and router weights for a 4,096-token chunk:
- each f32 logit against an f64 reference, within a bound on f32 accumulation error;
- every token's ids and weights against `moe::route` on the device's own logits;
- the ids against a routing of the f64 logits, where a mismatch is a cutoff tie only if f32 logits within each expert's own bound make the selection possible, an exact tie going to the lower id as the device's top-k gives it.

#### Scenario: Flash Next router
- **WHEN** `verify` runs for Flash Next on a GB10
- **THEN** the router row passes with every token's ids equal to `moe::route` on the device logits, and the count of tokens with a cutoff tie is reported

#### Scenario: Top-k swaps two experts
- **WHEN** the top-k writes a token's 9th and 10th ids in the wrong order
- **THEN** the top-k row fails, naming the token

#### Scenario: Interval ends that touch
- **WHEN** a token's f64 logits are 0 and 0 with zero bounds, and the device selects expert 1 of experts 0 and 1
- **THEN** the selection fails as unreachable, because expert 0 wins that exact tie; with the ids the other way round it passes, and the same holds for logits -0 and +0

#### Scenario: Interval ends between two f32 values
- **WHEN** a token's f64 logits are 1 and 1 + 2^-23 with bounds of 2^-24, and the device selects expert 0 of experts 0 and 1
- **THEN** the selection fails as unreachable, because expert 0's f32 logit is at most 1 and expert 1's at least 1 + 2^-23

#### Scenario: An interval end that rounds onto an f32 value
- **WHEN** a token's f64 logits are 0.75 and 1 with bounds of 0.25 - 2^-55 and 0, and the device selects expert 0
- **THEN** the selection fails as unreachable, though 0.75 + (0.25 - 2^-55) rounds to 1 in f64; with a bound of exactly 0.25 it passes

#### Scenario: An expert whose bound holds no f32 value
- **WHEN** a token's f64 logits are 0, 1 and -4 - 2^-22 with bounds of 2, 0.25 and 0, and the device selects expert 0 where the f64 routing selects expert 1
- **THEN** the check fails naming expert 2, because no f32 logit lies within its bound, though expert 2 is far from the cutoff

### Requirement: The MoE prefill bench times the routes the table check read

The bench SHALL time the routes the table check read, never reading the files again. A route path whose lookup finds anything but a regular file SHALL fail before any open. A regular file SHALL be opened without blocking, one at a time, and read only if the handle is a regular file with the looked-up device and inode. Only a path that does not exist SHALL be an absent layer; any other failure SHALL fail naming the file. A bench that times no layer SHALL fail rather than print sums.

#### Scenario: Route files replaced after the table check
- **WHEN** a route file is replaced with other valid routes after the replayed tables are checked
- **THEN** the bench times the routes the table check read, not the replacement

#### Scenario: Route file lookup fails
- **WHEN** looking up one layer's route file fails with an error other than not found, while another layer's file is readable
- **THEN** the check fails naming that file, instead of running on the readable layer alone

#### Scenario: Route path that is not a regular file
- **WHEN** one layer's route path, followed through any symlink, is a named pipe, a device or a directory, while another layer's file is readable
- **THEN** the check fails naming that path as not a regular file, without opening it

#### Scenario: Route path replaced after its lookup
- **WHEN** a route path found to be a regular file is replaced, before it is opened, by a named pipe with no writer or by a regular file with a different device or inode
- **THEN** the open returns without blocking and the check fails naming the path, reading nothing from the replacement

#### Scenario: Low descriptor limit
- **WHEN** all 48 layers' route files are present and the process has only a few file descriptors free
- **THEN** the read succeeds, holding one route file open at a time
