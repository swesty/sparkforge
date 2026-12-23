# Spec Delta

## MODIFIED Requirements

### Requirement: BF16 storage is a run option

BF16 storage SHALL be `checkpoint` unless the caller selects `bf12`. With `bf12`, each eligible linear is planned
in the 12-bit form and every other linear is unchanged. The eligible linears are those of a hybrid model that are
BF16 and are one of: `lm_head`, when it is not tied to the embedding; `hc_down_inject` and `hc_down_final`. The
plan SHALL list which linears are packed.

#### Scenario: Default
- **WHEN** no storage option is given
- **THEN** the plan is the same as before this change, byte for byte

#### Scenario: A tied head stays BF16
- **WHEN** `bf12` storage is selected and the model ties `lm_head` to the embedding
- **THEN** the head is planned in its stored form and a plan note says why

#### Scenario: Nothing eligible
- **WHEN** `bf12` storage is selected for a model with no eligible linear and no BF16 HyperConnection down linear
- **THEN** planning succeeds, no linear is packed, and a plan note says so

#### Scenario: Flash Next
- **WHEN** Flash Next is planned with `bf12` storage
- **THEN** `lm_head`, `hc_down_inject` and `hc_down_final` are packed, `hc_up` and every other linear are not, and a plan note lists the three

## ADDED Requirements

### Requirement: A down linear the 12-bit kernel cannot take fails bf12 planning

With `bf12` storage, a BF16 HyperConnection down linear that the 12-bit down kernel cannot take (a mixer of other
than 4 streams, or a shape that gets no down kernel) SHALL fail planning, naming the linear, whatever else is or is
not eligible.

#### Scenario: A mixer the 12-bit down kernel does not support
- **WHEN** `bf12` storage is selected for a hybrid model whose mixer has a stream count other than 4
- **THEN** planning fails, naming the linear and the stream count

#### Scenario: A tied head and an unsupported mixer
- **WHEN** `bf12` storage is selected for a hybrid model that ties `lm_head` to the embedding and whose mixer has 2 streams
- **THEN** planning fails, naming the down linear and the stream count, although the head alone would leave nothing eligible

#### Scenario: A mixer shape with no down kernel
- **WHEN** `bf12` storage is selected for a hybrid model of 4 streams whose hidden size is not a multiple of 256
- **THEN** planning fails, naming the linear and its hidden size


### Requirement: A packed HyperConnection down linear is budgeted at its packed bytes

A packed `hc_down_inject` or `hc_down_final` SHALL count 1.5 bytes per weight plus 8 bytes per row as its weight
bytes per launch, on top of the residual state bytes its kernel reads and writes, and its memory SHALL also count
its escape tables. Its kernel SHALL keep the BF16 plan's grid and threads per block.

#### Scenario: Flash Next down kernels
- **WHEN** Flash Next is planned with `bf12` storage
- **THEN** `hc_down_inject` reads 4,979,232 weight bytes per launch (324 rows of 15,360 bytes plus 8 bytes each) in place of 6,635,520, `hc_down_final` 4,917,760 in place of 6,553,600, and the two together 482.9 MB per token in place of 643.6 MB

#### Scenario: Launch shape
- **WHEN** the down linears are packed
- **THEN** each keeps one block of `hidden / 8` threads per output row
