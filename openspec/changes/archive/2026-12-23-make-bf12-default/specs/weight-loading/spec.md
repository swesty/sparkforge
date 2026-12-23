# Spec Delta

## MODIFIED Requirements

### Requirement: A BF16 matrix can load in a lossless 12-bit form

With BF16 storage set to `bf12` or `auto`, each BF16 matrix the plan packs SHALL load as three buffers: the packed
rows (1.5 bytes per weight), a row table (the row's exponent base and the start of its escapes) and an escape table.
A packed weight holds its sign and mantissa byte and a 4-bit code: codes 0 to 14 are an exponent offset from the
row's base, and code 15 marks a weight whose exact BF16 bits are in the escape table. Unpacking SHALL give back every
stored BF16 bit pattern.

#### Scenario: Round trip
- **WHEN** a matrix holding zeros, negative zeros, subnormals, infinities, NaNs and every exponent is packed and unpacked on the host
- **THEN** every element has its original 16 bits

#### Scenario: The base covers the most weights
- **WHEN** a row's exponents fall mostly in one window of 15 consecutive values
- **THEN** the row's base is the start of the window that holds the most weights, and only weights outside it are escapes

#### Scenario: Default storage
- **WHEN** BF16 storage is `checkpoint`
- **THEN** every BF16 matrix loads as stored and no row or escape table is allocated

#### Scenario: Auto loads what the plan packs
- **WHEN** a load plan is built with `auto` storage for a model whose plan keeps an eligible linear in its stored form
- **THEN** that linear's matrix loads as stored with no row or escape table, and each packed matrix gets its three buffers

### Requirement: A matrix that does not fit the 12-bit form fails the load

The escape table's size SHALL be fixed by the matrix's shape before any weight is read, so the load budget does not
depend on the data. A matrix with more escapes than the table holds, or with a row over the per-row escape limit,
SHALL fail the load with an error that names the tensor, the count and the storage option. The engine SHALL NOT
fall back to another form on its own.

#### Scenario: Too many escapes in one row
- **WHEN** one row of an eligible matrix has more escapes than the per-row limit
- **THEN** the load fails, naming the tensor, the row's escape count and the limit, and says to run with `checkpoint` storage

#### Scenario: The budget is known from the header
- **WHEN** the load plan is built from a checkpoint's headers with `bf12` storage
- **THEN** the three buffers of each eligible matrix have their final sizes, and the planned load bytes equal the bytes allocated

#### Scenario: Auto storage does not fall back after reading the weights
- **WHEN** a matrix the `auto` plan packs has a row over the per-row escape limit
- **THEN** the load fails as under `bf12`, naming the tensor and `checkpoint` storage, and no matrix is loaded in another form
