# Spec Delta

## ADDED Requirements

### Requirement: BF16 storage is a run option

BF16 storage SHALL be `checkpoint` unless the caller selects `bf12`. With `bf12`, each eligible linear is planned
in the 12-bit form and every other linear is unchanged. In this version one linear is eligible: `lm_head` of a
hybrid model, when it is BF16 and not tied to the embedding. The plan SHALL list which linears are packed.

#### Scenario: Default
- **WHEN** no storage option is given
- **THEN** the plan is the same as before this change, byte for byte

#### Scenario: A tied head stays BF16
- **WHEN** `bf12` storage is selected and the model ties `lm_head` to the embedding
- **THEN** the head is planned in its stored form and a plan note says why

#### Scenario: Nothing eligible
- **WHEN** `bf12` storage is selected for a model with no eligible linear
- **THEN** planning succeeds, no linear is packed, and a plan note says so

### Requirement: A packed linear is budgeted at its packed bytes

A packed linear's decode bytes per token SHALL be its packed rows plus its row table (1.5 bytes per weight plus 8
bytes per row), and its memory SHALL also count the escape table. The decode estimate SHALL use those bytes.

#### Scenario: Flash Next head
- **WHEN** Flash Next is planned with `bf12` storage
- **THEN** `lm_head` reads 955.5 MB per token (248,320 rows of 3,840 bytes plus 8 bytes each) in place of 1,271.4 MB

#### Scenario: Launch shape
- **WHEN** a linear is packed
- **THEN** its GEMV keeps the BF16 plan's grid, warps per block and rows per warp
