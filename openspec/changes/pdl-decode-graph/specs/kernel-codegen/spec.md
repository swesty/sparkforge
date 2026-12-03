## ADDED Requirements

### Requirement: Decode kernels read only weights before waiting for the previous kernel

Every Flash Next decode kernel SHALL call `pdl_entry()` (`griddepcontrol.launch_dependents`, then `griddepcontrol.wait`) before it reads any buffer an earlier kernel in the step writes and before any global write. Before that call a kernel SHALL only load its own weights, into registers or as an L2 prefetch.

#### Scenario: Weights before the wait
- **WHEN** the source of a HyperConnection, MXFP8 or BF16 decode GEMV is read
- **THEN** the code before `pdl_entry()` names no kernel parameter but its weights

#### Scenario: Every other kernel waits first
- **WHEN** the source of any other Flash Next decode kernel is read, the MoE kernels included
- **THEN** `pdl_entry()` is its first statement

### Requirement: Only a wait every thread reaches lists a kernel for PDL

`Generated.pdl` SHALL list every kernel with a wait every thread reaches: a top-level statement of its body, with no `return` before it. A call in a comment, a branch or a nested block SHALL not count, and neither SHALL a commented-out definition of the kernel.

#### Scenario: A commented-out wait
- **WHEN** a decode GEMV's only `pdl_entry();` is inside a `//` or `/* */` comment
- **THEN** the kernel is not in `Generated.pdl`, and the ordering check reports that it never waits

#### Scenario: A wait some threads skip
- **WHEN** a decode GEMV's only wait sits inside `if (threadIdx.x == 0)`, or follows an early `return`
- **THEN** the kernel is not in `Generated.pdl`, and the ordering check reports that it never waits

#### Scenario: Listed kernels exist
- **WHEN** Flash Next's kernels are generated
- **THEN** every entry in `Generated.pdl` is a generated kernel, and every decode launch's kernel is in it
