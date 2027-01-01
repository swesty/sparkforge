## ADDED Requirements

### Requirement: Mixer prefill kernels take streams in rows or in tiles

`hc_prefill_combine_down` SHALL read its streams, and write the combined ones, each in rows `[token][stream][column]` or in tiles `[token / 128][stream][column / 32][token % 128][column % 32]`, as its caller says for each buffer. `hc_prefill_up` and `hc_prefill_up_mx8` SHALL read either. The layout SHALL NOT change any output value's bits. Rows of a tile past the chunk's last token SHALL NOT be written. The exact combine and down kernels SHALL take rows only.

#### Scenario: Tiles in and out
- **WHEN** the same 16,384 tokens go through a mixer in rows and in tiles
- **THEN** the combined streams, factors, activated rows, injections and output hold the same bits for every token

#### Scenario: Chunk of 100 tokens in tiles
- **WHEN** a tiled chunk ends inside a 128-token tile
- **THEN** the places of tokens 100 to 127 keep their values

### Requirement: The one pass reads down weights in the order of its steps

`hc_prefill_combine_down` SHALL read the down and injection weights from one buffer ordered `[stream][column / 32][row][column % 32]`, the injection rows after the down rows. With 12-bit storage `hc_prefill_unpack` SHALL write that order. With BF16 storage `hc_prefill_repack` SHALL copy the checkpoint's rows into it, and SHALL be generated only for a plan with the one pass and BF16 down weights.

#### Scenario: Two storages
- **WHEN** the same weights are stored in 12 bits and in BF16
- **THEN** the unpack and the repack kernel leave the same bits in the buffer

#### Scenario: Exact kernels
- **WHEN** a plan has only the exact kernels
- **THEN** the unpack kernel writes whole rows, and no repack kernel is generated

### Requirement: Mixer calls check the stream and weight layouts

The host calls SHALL refuse, before any launch, a tiled buffer that does not hold whole 128-token tiles, a tiled buffer given to the exact kernels, and a one-pass mixer without the buffer for step-ordered weights.

#### Scenario: Room for 100 rows only
- **WHEN** a tiled state of 100 tokens has room for 100 rows
- **THEN** the call fails naming the state and the bytes that 128 rows need

## MODIFIED Requirements

### Requirement: 12-bit down weights are rebuilt before the mixer reads them

When the plan stores the down weights in 12 bits, `hc_prefill_unpack` SHALL rebuild one mixer's BF16 down and injection weights bitwise, escapes included, in the order the mixer's kernels read them. It SHALL be generated only for such a plan.

#### Scenario: Escapes at stream boundaries
- **WHEN** the packed rows hold escapes at every stream's first and last column and one row at the escape limit
- **THEN** the rebuilt weights equal the originals bitwise, in rows and in the order of the one pass's steps

#### Scenario: BF16 storage
- **WHEN** the plan keeps the checkpoint's BF16 down weights
- **THEN** no unpack kernel is generated, and the exact down kernel reads those weights directly

### Requirement: The default mixer down kernel applies the norm factor after the product

In a plan with the one pass, `hc_prefill_combine_down` SHALL replace `hc_prefill_combine` and `hc_prefill_down`. It SHALL write the same combined state and norm factors as the combine. It SHALL multiply `bf16(c + c w)` by the down rows, `c` the combined stream and `w` the norm weight, and scale each stream's sum by that stream's factor. Every other rounding point SHALL be the down kernel's.

#### Scenario: Source of the default
- **WHEN** Flash Next's source is generated without an option
- **THEN** it has the one-pass and up kernels and the unpack or repack kernel that its storage needs, and neither the combine nor the down kernel

#### Scenario: Two runs
- **WHEN** the same chunk runs twice through the one pass
- **THEN** the outputs are bitwise equal
