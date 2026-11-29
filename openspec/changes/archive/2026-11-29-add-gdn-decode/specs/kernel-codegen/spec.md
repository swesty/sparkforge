## ADDED Requirements

### Requirement: The fused GDN input projection convolves its q, k and v rows

With a GDN plan, `gemv_gdn_in_proj` SHALL take `conv_w`, `conv_in` and `conv_out` after `y`. Each q, k and v row SHALL write `bf16(silu(c0 w0 + c1 w1 + c2 w2 + p w3))`, where `c` are its three stored BF16 inputs (oldest first) and `p` is its BF16 projection, and SHALL write `[c1, c2, p]` to `conv_out`. The z, a and b rows SHALL be stored as projected. `conv_in` and `conv_out` MAY alias.

#### Scenario: Flash Next conv epilogue
- **WHEN** Flash Next is emitted
- **THEN** `gemv_gdn_in_proj` has 7 arguments and convolves its first 10,240 rows

### Requirement: The GDN recurrence follows the fork's gated delta rule

`gdn_recurrence(in, A_log, dt_bias, norm_w, state_in, state_out, y)` SHALL run one CTA per value head: L2-normalize q and k (eps 1e-6 inside the root), scale q by DK^-1/2, set `g = -exp(A_log) softplus(a + dt_bias)` (linear above 20) and `beta = sigmoid(b)`, step the FP32 state, write `o = bf16(h q)`, then `y = bf16(o rstd w sigmoid(z))`. The two state pointers MAY alias.

#### Scenario: Flash Next recurrence
- **WHEN** Flash Next is emitted
- **THEN** `gdn_recurrence` has grid (48, 1, 1), 512 threads and no dynamic shared memory

## MODIFIED Requirements

### Requirement: Hybrid plans generate no kernels until their op classes exist

For a hybrid plan, code generation SHALL emit source only for kernels that exist, each when
planned: NVFP4 GEMVs that tile, MXFP8 GEMVs, HyperConnection mixer kernels, `moe_router`, the MoE
layer's kernels (`moe_mixed_gate_up` and `moe_mixed_down`, or the composed `silu_mul` and
`moe_combine`), the QSA indexer's two kernels and `gdn_recurrence`. Every other op class SHALL be
`planned` with no source. Its cache key SHALL include the plan.

#### Scenario: Flash Next emit
- **WHEN** `sparkforge emit configs/qwen3.8-flash-next-nvfp4.json` runs
- **THEN** its eight GEMVs, `gemv_hc_down_inject`, `gemv_hc_down_final`, `gemv_hc_up`, `moe_router`, `moe_mixed_gate_up`, `moe_mixed_down`, `qsa_index_prep`, `qsa_index_select` and `gdn_recurrence` are `generated`, every other op class is `planned`, and the source contains exactly those seventeen `__global__` functions

#### Scenario: Hybrid without NVFP4 experts
- **WHEN** a hybrid config maps its routed experts to MXFP8 and every other module to BF16
- **THEN** the three HyperConnection kernels, `moe_router`, `qsa_index_prep` and `qsa_index_select` are `generated`; with top-33 routing and a 64-wide indexer head as well, only the three HyperConnection kernels are, and the source contains exactly those three `__global__` functions
