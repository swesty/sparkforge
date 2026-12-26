## ADDED Requirements

### Requirement: Two blocks of a grouped prefill GEMM share an SM

`gemm_moe_gate_up_fp4` and both modes of `gemm_moe_down_fp4` SHALL be compiled for two resident blocks per SM: at most 128 registers a thread at 256 threads, with no local memory. The `gate_up` epilogue SHALL hold one f32 per row and intermediate column in shared memory: the gate value, replaced in place by SiLU(gate) x up.

#### Scenario: Registers and shared memory on GB10
- **WHEN** Flash Next's grouped kernels are loaded on GB10 for 2,048 and for 16,384 prompt tokens
- **THEN** each GEMM uses 0 bytes of local memory, and its registers, shared memory and threads let two blocks run on one SM at once

### Requirement: The down kernel waits on no load between its adds

In atomic mode, `gemm_moe_down_fp4` SHALL read all its rows' token indices before its first reduction. Each reduction SHALL be one that returns no value (`RED`, not `ATOM`).

#### Scenario: No load between adds
- **WHEN** Flash Next's source is generated
- **THEN** `gemm_moe_down_fp4` reads the route table's tokens once, ahead of the add loop, and adds with `red.relaxed.gpu.global.add.noftz.bf16x2`
