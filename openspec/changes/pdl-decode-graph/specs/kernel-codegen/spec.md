## ADDED Requirements

### Requirement: Decode kernels read only weights before waiting for the previous kernel

Every Flash Next decode kernel SHALL call `pdl_entry()` (`griddepcontrol.launch_dependents`, then `griddepcontrol.wait`) before it reads any buffer an earlier kernel in the step writes and before any global write. Before that call a kernel SHALL only load its own weights, into registers or as an L2 prefetch. `Generated.pdl` SHALL list every kernel whose body executes a wait; a call inside a comment SHALL not count.

#### Scenario: Weights before the wait
- **WHEN** the source of a HyperConnection, MXFP8 or BF16 decode GEMV is read
- **THEN** the code before `pdl_entry()` names no kernel parameter but its weights

#### Scenario: Every other kernel waits first
- **WHEN** the source of any other Flash Next decode kernel is read, the MoE kernels included
- **THEN** `pdl_entry()` is its first statement

#### Scenario: A commented-out wait
- **WHEN** a decode GEMV's only `pdl_entry();` is inside a `//` or `/* */` comment
- **THEN** the kernel is not in `Generated.pdl`, and the ordering check reports that it never waits

#### Scenario: Listed kernels exist
- **WHEN** Flash Next's kernels are generated
- **THEN** every entry in `Generated.pdl` is a generated kernel, and every decode launch's kernel is in it
