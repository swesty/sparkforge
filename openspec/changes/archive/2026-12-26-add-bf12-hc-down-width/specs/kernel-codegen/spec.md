## MODIFIED Requirements

### Requirement: A linear stored in 12 bits has a 12-bit width variant

When the plan stores a BF16 linear in the lossless 12-bit form, its width variants SHALL read that form and take the
12-bit kernel's arguments. Each row SHALL have the bits of the 12-bit M = 1 kernel, which are the BF16 kernel's bits.
A HyperConnection down linear's width variants SHALL be generated whenever its 12-bit M = 1 kernel is. A packed linear
with no 12-bit M = 1 kernel SHALL list its width variants as `planned`.

#### Scenario: lm_head at width 5 in 12 bits
- **WHEN** Flash Next is generated with `--bf16-storage bf12 --verify-rows 5`
- **THEN** the manifest lists `gemv_lm_head_m5` as `generated` with the arguments `P`, `table`, `escapes`, `x` and `y`

#### Scenario: HyperConnection down at width 5 in 12 bits
- **WHEN** Flash Next is generated with the default storage (`auto`) and `--verify-rows 5`
- **THEN** the manifest lists `gemv_hc_down_inject_m5` and `gemv_hc_down_final_m5` as `generated` with the 12-bit HyperConnection down kernel's arguments, and the plan has no note that they stay planned
- **AND** with `--bf16-storage checkpoint` both are `generated` with the BF16 HyperConnection down kernel's arguments

## ADDED Requirements

### Requirement: The 12-bit HyperConnection down width kernel decodes each weight once per launch

The width-M down kernel for a down linear stored in 12 bits SHALL rebuild each weight's exact BF16 bits once per
launch, before it waits on the previous kernel, and use them for all M tokens. Each token SHALL get the BF16 width
kernel's combine, norm and projection in its order, so its outputs have the bits of the 12-bit M = 1 kernel run on that
token alone. The BF16 width kernel's source SHALL be unchanged.

#### Scenario: Same bits as M = 1 per token
- **WHEN** the 12-bit width-8 down kernel runs on 8 tokens
- **THEN** each token's three outputs equal the 12-bit M = 1 kernel's on that token, bit for bit

#### Scenario: Escapes decoded once
- **WHEN** a packed row has escaped weights, including in the first and last columns of a stream
- **THEN** every token of the width kernel gets the escaped weight's bits, read once per launch

#### Scenario: BF16 width kernel unchanged
- **WHEN** Flash Next is generated with `--bf16-storage checkpoint --verify-rows 5` before and after this change
- **THEN** the source of `gemv_hc_down_inject_m5` is byte-identical
