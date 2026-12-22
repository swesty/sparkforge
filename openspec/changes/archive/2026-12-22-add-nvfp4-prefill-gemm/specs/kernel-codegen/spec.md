## ADDED Requirements

### Requirement: Grouped W4A4 prefill kernels are generated from the grouped plan

When the plan has a grouped prefill plan, codegen SHALL generate `quant_fp4_rows`, `gemm_moe_gate_up_fp4`, `gemm_moe_down_fp4` (atomic and ordered modes) and `moe_prefill_combine` with every shape `constexpr`, and list each in the manifest as `generated`. Without a grouped plan, none of them SHALL be listed.

#### Scenario: Flash Next manifest
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is generated
- **THEN** the manifest lists the five entries as `generated`, and the per-linear `gemm_expert_gate_up` and `gemm_expert_down` entries stay `planned` with no source

#### Scenario: Compiles for the FP4 tensor cores
- **WHEN** the generated source is compiled by the runtime for GB10
- **THEN** it compiles with the block-scaled `mma.sync kind::mxf4nvf4 m16n8k64` instruction, and a compile for a target without the `a` suffix is refused

### Requirement: Activations are quantized to NVFP4 once per token

`quant_fp4_rows` SHALL quantize each BF16 row with a global scale g = 1 / `input_scale`: per 16-value block, the E4M3 scale e = E4M3(g x amax / 6), round to nearest even, saturating; each value's code is E2M1(x x g / e), round to nearest even, saturating. A block with e = 0 SHALL get all-zero codes. Codes and scales SHALL equal the host quantizer's bit for bit.

#### Scenario: Ordinary row
- **WHEN** a 2,560-wide BF16 row is quantized with `input_scale` 0.0074
- **THEN** every code and scale byte equals the host quantizer's

#### Scenario: Zero and saturated blocks
- **WHEN** one block is all zeros and another has amax x g / 6 above 448
- **THEN** the first gets scale byte 0x00 and zero codes, and the second scale 448 (0x7E) with saturated codes

### Requirement: Quantized rows are stored in the tensor-core K order

Each quantized row SHALL hold its codes with the bytes of every 8-byte (16-value) block in the order 0, 1, 4, 5, 2, 3, 6, 7, followed by K/16 scale bytes in block order, so that one `m16n8k64` A fragment reads them against the decode GEMV's packed weights without a shuffle.

#### Scenario: Round trip
- **WHEN** a quantized row is read back and its bytes un-permuted on the host
- **THEN** it equals the host quantizer's row in natural K order

### Requirement: A route table is the grouped kernels' only routing input

The grouped kernels SHALL read routing only from a route table on the device. The table holds:
- each sorted row's token and routing weight;
- for each token, the sorted row of each of its k slots;
- one (expert, first row, row count) entry per M-tile, and the tile count.

An expert's rows SHALL be contiguous and cut into M-tiles of at most BM rows.

#### Scenario: Built from routes
- **WHEN** the host builds a table from 4,096 tokens' top-10 ids and weights
- **THEN** it has 40,960 rows, each expert's rows are contiguous and in token order, and each token's 10 slot rows point back to it

#### Scenario: Bad expert id
- **WHEN** a route names expert 512 in a 512-expert model
- **THEN** building the table fails naming the token, the slot and the id

### Requirement: The gate/up kernel fuses SiLU and requantizes per expert

For each M-tile, `gemm_moe_gate_up_fp4` SHALL gather its rows' quantized tokens. It SHALL compute gate and up in f32 with block-scaled `mma`, apply the gate/up `input_scale` and each projection's own `weight_scale_2`, and form SiLU(gate) x up. It SHALL quantize the result as `quant_fp4_rows` does, with the expert's own `down` `input_scale`, into the sorted row.

#### Scenario: Different down scales per expert
- **WHEN** two experts' `down` `input_scale` values differ by 743x
- **THEN** each expert's intermediate is quantized with its own scale, and neither has blocks that saturate because of the other's scale

#### Scenario: Ragged tile
- **WHEN** an expert has 37 rows at BM = 128
- **THEN** its 37 intermediate rows are written and no other sorted row is

### Requirement: The down kernel adds each routed row into the token's accumulator

`gemm_moe_down_fp4` SHALL multiply each sorted row's f32 product by the expert's `down` `input_scale`, its `down` `weight_scale_2` and the row's routing weight. In atomic mode it SHALL add the result into the token's row of a BF16 accumulator, one `bf16x2` reduction to global memory per column pair, in the planned N-group order; it SHALL NOT clear the accumulator.


#### Scenario: Accumulates onto existing values
- **WHEN** the accumulator holds 1.0 everywhere before the launch
- **THEN** every element afterwards is 1.0 plus the sum of that token's 10 weighted expert outputs, within tolerance

### Requirement: The atomic combine's error is bounded by k BF16 half-steps

Each atomic add rounds to BF16, so the atomic path's error per element SHALL be bounded by k half-steps of BF16 at the accumulator's magnitude, plus each contribution's own BF16 rounding, and not by the stage tolerance: k same-sign contributions under half a step can all be lost. Production SHALL keep the atomic BF16 path unless SHA-773's golden logprobs show the loss matters.

#### Scenario: Aligned contributions under half a step
- **WHEN** an element at 1.0 receives 10 contributions of 0.0035 each (half a BF16 step above 1.0 is 2^-8)
- **THEN** the atomic path leaves it at 1.0, within the bound of 10 x 2^-8, and the ordered path gives 1.03125

### Requirement: The ordered mode sums each token's experts in slot order

In ordered mode, `gemm_moe_down_fp4` SHALL store each sorted row's weighted f32 output, and `moe_prefill_combine` SHALL add a token's rows to its BF16 accumulator row in slot order 0 to k-1, one f32 add per slot, and round the sum to BF16 once. Two runs on the same inputs SHALL give bitwise identical accumulators.

#### Scenario: Repeat
- **WHEN** the ordered path runs twice on the same chunk and accumulator contents
- **THEN** the two accumulators are bitwise identical

### Requirement: The grouped kernels read the decode GEMV's packed experts

The grouped kernels SHALL read expert weights and scales from the decode GEMV's per-layer buffers in the packed tile layout, with no second copy. They SHALL convert scale bytes from S0E5M3 to E4M3 assuming every scale is normal; the host launch enforces that.

#### Scenario: Same buffers as decode
- **WHEN** a layer's grouped launch is bound
- **THEN** its weight and scale arguments are the `gate_up.weight`, `gate_up.scale`, `down.weight` and `down.scale` buffers the decode GEMV reads

### Requirement: A route table is validated before it reaches the device

A route table SHALL reach the device only through a constructor that validates it: every row's token below T, a finite routing weight per row, `slot_row` a permutation of the rows whose slot (t, s) is a row of token t, M-tiles of 1 to BM rows of an expert below E covering the rows in order, and each token's k slots in k distinct experts.

#### Scenario: Repeated expert in a token
- **WHEN** a route file gives one token expert 0 in all ten slots
- **THEN** the table is refused naming the token and two of the slots, before `verify --bench` allocates anything

#### Scenario: Route table index out of range
- **WHEN** a valid table's first row is given token T
- **THEN** the upload fails naming the row and the token

### Requirement: A grouped launch runs only kernels generated for its plan

The host call SHALL fail before launching unless the engine's compiled source holds the grouped kernels generated for the launch's plan: plans of one model at two chunk sizes share kernel names but not their N group or tile bound.

#### Scenario: Engine built for another chunk size
- **WHEN** an engine compiled for 2,048 tokens (N group 20) is launched with the 4,096-token plan (N group 10)
- **THEN** the launch fails before any GPU work, naming the plan the kernels were not generated for

### Requirement: Grouped prefill launches go through a checked host call

A host call SHALL launch the grouped kernels for T tokens with the planned grid bound, on a checked layer. It SHALL fail before launching when:
- the layer was checked for another expert count or width than the plan's;
- T exceeds the planned tokens, or its M-tiles exceed CUDA's grid height;
- a buffer is shorter than T and the plan need, or misaligned for its copies;
- the route table was built for another T, k or BM.

#### Scenario: Chunk larger than planned
- **WHEN** a 16,385-token chunk is launched on a plan for 16,384 tokens
- **THEN** the launch fails naming both lengths

### Requirement: A grouped launch takes a layer's buffers only as a checked layer

A launch SHALL take a layer's six expert buffers only as a checked layer, whose one constructor reads the buffers' scales back once and fails, naming the layer, unless: each buffer is exactly one layer's size and aligned; every `gate_up.scale` and `down.scale` byte is a normal E4M3 scale; every gate and up `input_scale` is one finite, positive value and every `down` one finite and positive; every `weight_scale_2` is finite and positive. No separately built record SHALL stand in for these facts.

#### Scenario: Gate and up input scales differ across experts
- **WHEN** expert 0's gate and up input scales are 0.001 and expert 1's are 0.01
- **THEN** the layer check fails naming expert 1 and both values, whatever another layer's check found

#### Scenario: Layer with a subnormal scale
- **WHEN** a layer's routed-expert scales include one subnormal byte
- **THEN** the layer check fails naming the layer and the count, and nothing is launched
