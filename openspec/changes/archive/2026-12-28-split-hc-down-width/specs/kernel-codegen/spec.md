# kernel-codegen

## ADDED Requirements

### Requirement: The width-M HyperConnection down combines and normalizes each token once

The width-M HyperConnection down SHALL run as two kernels. `hc_down_pre_m<M>` SHALL compute each token's combined state
and normalized streams once, for both down linears. The row kernels `gemv_hc_down_*_m<M>` SHALL then project the
normalized streams, loading each weight once for all M tokens. Each token's outputs SHALL have the bits of the M = 1 down
kernel run on that token alone.

#### Scenario: Width 5 kernels
- **WHEN** Flash Next is generated with `--verify-rows 5`
- **THEN** the manifest lists one `hc_down_pre_m5`, `generated`, with a grid of 20 blocks of 320 threads and the arguments `state`, `block_output`, `injection`, `norm_weight`, `state_out` and `normalized`
- **AND** `gemv_hc_down_inject_m5` and `gemv_hc_down_final_m5` take their weights, `normalized` and `y`

#### Scenario: Same bits as M = 1 per token
- **WHEN** the two width-8 kernels run on 8 tokens, with or without a pending combine
- **THEN** each token's three outputs equal the M = 1 down kernel's on that token, bit for bit

#### Scenario: No verify width
- **WHEN** Flash Next is generated without `--verify-rows`
- **THEN** the manifest lists no `hc_down_pre_m<M>`

### Requirement: The width-M HyperConnection down does not declare step inputs constant

Neither kernel of the width-M HyperConnection down SHALL declare a buffer that an earlier kernel of the step writes as
`const T* __restrict__`. The assembler may move a load of such a parameter above the wait on the previous kernel. The
kernels' weights MAY be declared so.

#### Scenario: Step inputs are plain pointers
- **WHEN** the source of the width down kernels is read for any width from 2 to 8, in either storage
- **THEN** `state`, `block`, `inj` and `normed` are declared `const bf16*` without `__restrict__`, and none is named before `pdl_entry()`

### Requirement: The 12-bit HyperConnection down row kernel decodes each weight once per launch

The width-M row kernel for a down linear stored in 12 bits SHALL rebuild each weight's exact BF16 bits once per launch,
before it waits on the previous kernel, and use them for all M tokens. Each token SHALL get the BF16 row kernel's
projection in its order.

#### Scenario: Same bits as the 12-bit M = 1 kernel
- **WHEN** the 12-bit width-8 down kernels run on 8 tokens
- **THEN** each token's three outputs equal the 12-bit M = 1 kernel's on that token, bit for bit

#### Scenario: Escapes decoded once
- **WHEN** a packed row has escaped weights, including in the first and last columns of a stream
- **THEN** every token of the row kernel gets the escaped weight's bits, read once per launch

## MODIFIED Requirements

### Requirement: A linear stored in 12 bits has a 12-bit width variant

When the plan stores a BF16 linear in the lossless 12-bit form, its width variants SHALL read that form and take the
12-bit kernel's weight arguments. Each row SHALL have the bits of the 12-bit M = 1 kernel, which are the BF16 kernel's bits.
A HyperConnection down linear's width variants SHALL be generated whenever its 12-bit M = 1 kernel is. A packed linear
with no 12-bit M = 1 kernel SHALL list its width variants as `planned`.

#### Scenario: lm_head at width 5 in 12 bits
- **WHEN** Flash Next is generated with `--bf16-storage bf12 --verify-rows 5`
- **THEN** the manifest lists `gemv_lm_head_m5` as `generated` with the arguments `P`, `table`, `escapes`, `x` and `y`

#### Scenario: HyperConnection down at width 5 in 12 bits
- **WHEN** Flash Next is generated with the default storage (`auto`) and `--verify-rows 5`
- **THEN** the manifest lists `gemv_hc_down_inject_m5` and `gemv_hc_down_final_m5` as `generated` with the 12-bit HyperConnection down kernel's six weight arguments, then `normalized` and `y`, and the plan has no note that they stay planned
- **AND** with `--bf16-storage checkpoint` both are `generated` with `W_down`, `W_inject`, `normalized` and `y`

## REMOVED Requirements

### Requirement: The 12-bit HyperConnection down width kernel decodes each weight once per launch

**Reason**: The width down is now two kernels, and the BF16 one changes with it, so the scenario that kept its source
byte-identical no longer holds.
**Migration**: "The 12-bit HyperConnection down row kernel decodes each weight once per launch" keeps the rest.
