# Spec Delta

## MODIFIED Requirements

### Requirement: BF16 storage is a run option

BF16 storage SHALL be `checkpoint`, `bf12` or `auto`, and no storage option SHALL mean `auto`. `bf12` packs every
eligible linear into the 12-bit form or fails planning; `auto` packs each eligible linear a 12-bit kernel takes and
keeps the rest in their stored form. Eligible: a hybrid model's BF16 `lm_head` when untied, `hc_down_inject` and
`hc_down_final`. Other linears are unchanged. The plan SHALL list which linears are packed.

#### Scenario: Default
- **WHEN** no storage option is given
- **THEN** storage is `auto`

#### Scenario: Checkpoint storage
- **WHEN** `checkpoint` storage is selected
- **THEN** no linear is packed and the plan is the one the model had before 12-bit storage existed, byte for byte

#### Scenario: A model that is not hybrid keeps its plan by default
- **WHEN** a dense or MoE model (no hybrid mixer, so no eligible linear) is planned with no storage option or with
  `auto`, whether or not it ties `lm_head` to the embedding
- **THEN** its plan is its `checkpoint` plan byte for byte, with no storage note

#### Scenario: A tied head stays BF16
- **WHEN** `bf12` storage is selected, or `auto` storage for a hybrid model, and the model ties `lm_head` to the
  embedding
- **THEN** the head is planned in its stored form and a plan note says why

#### Scenario: Nothing eligible
- **WHEN** `bf12` storage is selected for a model with no eligible linear and no BF16 HyperConnection down linear
- **THEN** planning succeeds, no linear is packed, and a plan note says so

#### Scenario: Flash Next
- **WHEN** Flash Next is planned with `bf12` storage, with `auto` storage, or with no storage option
- **THEN** `lm_head`, `hc_down_inject` and `hc_down_final` are packed, `hc_up` and every other linear are not, and a plan note lists the three

## ADDED Requirements

### Requirement: Auto storage keeps a linear no 12-bit kernel takes in its stored form

With `auto` storage, an eligible linear that `bf12` storage would fail planning on SHALL keep its stored BF16 form
and its BF16 kernel, and a plan note SHALL name the linear and the reason. Every other eligible linear SHALL be
packed as under `bf12`, so a model `bf12` plans in full gets the same plan under `auto`.

#### Scenario: A head width with no 12-bit layout
- **WHEN** `auto` storage is selected for a hybrid model with an untied BF16 `lm_head` whose K is not a multiple of 512
- **THEN** planning succeeds, `lm_head` keeps its BF16 GEMV, and a plan note names `lm_head` and its K

#### Scenario: A mixer the 12-bit down kernel does not support
- **WHEN** `auto` storage is selected for a hybrid model whose mixer has a stream count other than 4
- **THEN** planning succeeds, the down linears keep the BF16 down kernel, and a plan note names them and the stream count

#### Scenario: A mixer shape with no down kernel
- **WHEN** `auto` storage is selected for a hybrid model of 4 streams whose hidden size is not a multiple of 256
- **THEN** planning succeeds, the down linears keep their stored form, and a plan note names them and the hidden size

#### Scenario: Flash Next under auto is Flash Next under bf12
- **WHEN** Flash Next is planned with `auto` storage and with `bf12` storage
- **THEN** the two plans are byte for byte the same apart from the storage name in their notes

#### Scenario: Explicit bf12 stays strict
- **WHEN** `bf12` storage is selected for a model that `auto` plans with a kept linear
- **THEN** planning fails as before, naming the linear
