## MODIFIED Requirements

### Requirement: A mixed MoE layer fuses when its tiles pair

A mixed layer SHALL be `MixedFused` when hidden and the expert width are multiples of 64 and 2 × max(hidden, width) bytes fit a block's shared memory, else `Composed` if its kernels fit. Each launch's routed splits SHALL put about 20 warps per SM on its routed units (gate/up tile pairs, down tiles), with at least 4 K tiles per split. The shared expert SHALL add width + 1 gate/up warps and one down warp per row, 8 warps per CTA.

#### Scenario: Flash Next geometry
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** gate/up has 10 splits of 16 K tiles (125 routed and 81 shared CTAs) and down 3 splits of 14 (150 routed and 320 shared CTAs)

#### Scenario: Composed fallback
- **WHEN** Flash Next is planned with expert width 672
- **THEN** `moe_layer` is `Composed`, and `silu_mul` and `moe_combine` are generated in place of the F9 kernels

## ADDED Requirements

### Requirement: MoE kernels are planned only when they fit a block

`moe_router` SHALL be planned only when its staged x (2 × hidden bytes) plus its static shared memory (8 × experts + 12 × warps + 4 × top-k + 4 bytes, rounded up to 8) fit the target's per-block limit. A layer path SHALL be chosen only when every one of its kernels fits: for `Composed`, each of the four GEMVs' staged activation and `moe_combine`'s static reduction. A router or layer left out SHALL get a plan note naming the kernel and its bytes.

#### Scenario: Router past the block limit
- **WHEN** Flash Next is planned for a target with 4 KiB of shared memory per block
- **THEN** there is no `moe_router` and no `moe_layer`, and a note says `moe_router` needs 9,360 B (5,120 B for x, 4,240 B static)

#### Scenario: Composed kernel past the block limit
- **WHEN** Flash Next is planned with expert width 4,704 for a target with 9,360 B per block (the router's need)
- **THEN** there is no `moe_layer`, a note says the composed layer needs 9,408 B for `gemv_shared_down`, and with 9,408 B per block the layer is `Composed` with all seven kernels within the limit
