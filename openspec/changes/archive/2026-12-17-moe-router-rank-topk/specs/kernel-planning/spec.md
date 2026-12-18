## MODIFIED Requirements

### Requirement: MoE kernels are planned only when they fit a block

`moe_router` SHALL be planned only when its staged x (2 × hidden bytes) plus its static shared memory (8 × experts + 8 × ceil(experts / 32) + 4 × warps + 4 × top-k + 16 bytes, rounded up to 16) fit the target's per-block limit. A layer path SHALL be chosen only when every one of its kernels fits: for `Composed`, each of the four GEMVs' staged activation and `moe_combine`'s static reduction. A router or layer left out SHALL get a plan note naming the kernel and its bytes.

#### Scenario: Router past the block limit
- **WHEN** Flash Next is planned for a target with 4 KiB of shared memory per block
- **THEN** there is no `moe_router` and no `moe_layer`, and a note says `moe_router` needs 9,440 B (5,120 B for x, 4,320 B static)

#### Scenario: Composed kernel past the block limit
- **WHEN** Flash Next is planned with expert width 4,768 for a target with 9,440 B per block (the router's need)
- **THEN** there is no `moe_layer`, a note says the composed layer needs 9,536 B for `gemv_shared_down`, and with 9,536 B per block the layer is `Composed` with all seven kernels within the limit

#### Scenario: BF16 fused at the block limit
- **WHEN** Qwen3-30B-A3B is planned for targets with 12,288 B and 12,287 B per block
- **THEN** the first plans a `Bf16Fused` layer whose `moe_down` stages 12,288 B, and the second has no layer and a note that the BF16 fused layer needs 12,288 B for `moe_down`
