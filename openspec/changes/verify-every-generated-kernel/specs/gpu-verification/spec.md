## ADDED Requirements

### Requirement: Every generated kernel is checked or fails verification

After every check has run, `verify` SHALL add a failing row for each kernel whose manifest status is `generated` and that no check covered, naming the kernel and saying whether the engine loaded a function for it. A check covers the kernel its row is named for; a row named for more than one kernel (decode attention's split and combine, and each MoE layer path) SHALL also cover the entries it launched. Kernels whose status is `planned` SHALL NOT need a row (`codegen::unchecked_kernels`).

#### Scenario: A check returns without a row
- **WHEN** a generated kernel's lookup fails, or its check no longer pushes a row
- **THEN** `verify` reports a failing row naming that kernel and exits non-zero

#### Scenario: Shipped plans
- **WHEN** `verify` runs on a GB10 for Flash Next, Llama 3.1 8B, and Qwen3-30B-A3B in BF16 and NVFP4
- **THEN** every generated kernel has a row and no row reports an unchecked kernel
