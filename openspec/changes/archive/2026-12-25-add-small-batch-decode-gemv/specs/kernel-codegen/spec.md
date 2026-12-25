## ADDED Requirements

### Requirement: Width variants are separate entries beside an unchanged M = 1 kernel

Each verify width SHALL add an entry named after the M = 1 entry with the suffix `_m<M>`, for example
`gemv_lm_head_m5` or `moe_mixed_gate_up_m8`.

- A width variant SHALL come from a width template that computes each row with the M = 1 kernel's per-row arithmetic:
  the same lane slicing of K, the same K-split, the same multiply-add order and the same cross-lane reduction.
- The M = 1 kernel SHALL keep its entry name, and its source text SHALL be the same whether or not verify widths are
  given.

#### Scenario: Width 5 entries
- **WHEN** Flash Next is generated with `--verify-rows 5`
- **THEN** the manifest lists `gemv_gdn_in_proj` and `gemv_gdn_in_proj_m5`, `gemv_lm_head` and `gemv_lm_head_m5`, and `moe_router_m5`, `moe_mixed_gate_up_m5` and `moe_mixed_down_m5`, each `generated`

#### Scenario: M = 1 kernels unchanged by widths
- **WHEN** Flash Next is generated once without verify widths and once with `--verify-rows 4,5,8`
- **THEN** the source text of every M = 1 kernel is the same in both

### Requirement: Every width variant has a manifest entry

Every width variant SHALL have a manifest entry with its grid, block, dynamic shared memory, status and arguments. A
variant whose plan carries a shared-memory note SHALL be `planned` and have no source.

#### Scenario: A variant over the limit
- **WHEN** a width variant's staged activations exceed 101,376 B
- **THEN** its manifest entry is `planned`, names the shared-memory note, and has no source

### Requirement: Each weight is read once for all rows of a launch

A dense variant SHALL load each weight element from memory once per launch and apply it to all M activation rows.

A routed-expert variant SHALL work from the distinct experts the M rows selected, and SHALL read each distinct expert's
weights once per launch and apply them to every row that selected it. The shared expert SHALL be read once for all M
rows.

#### Scenario: Shared experts across rows
- **WHEN** the width-5 MoE layer runs on five rows whose top-k sets have 33 distinct experts in a layer
- **THEN** that layer's routed weights are read for 33 experts, not 50

### Requirement: Rows are bitwise invariant in the launch width

For every variant, row m of a width-M launch SHALL be bitwise equal to an M = 1 launch on the same input row, whatever
the other M − 1 rows contain. The GDN conv channels are the exception, fixed by a later requirement.

- Row results SHALL NOT depend on reductions across rows.
- The MoE router SHALL select each row's top-k exactly as at M = 1, with the same tie rule.
- The mixed MoE layer SHALL combine each row's experts in that row's slot order, as at M = 1.

#### Scenario: Neighbours do not matter
- **WHEN** row 0 is launched at width 8 once beside seven random rows and once beside seven copies of itself
- **THEN** row 0's output is bitwise identical in both launches and equal to its M = 1 output

### Requirement: The width-M GDN input projection runs the causal conv token by token

`gemv_gdn_in_proj_m<M>` SHALL apply the M = 1 kernel's fused conv1d and SiLU epilogue to its M rows in order, as M
consecutive decode steps would. Row 0 SHALL use the conv state passed in, and row m the state left by row m − 1. The z,
a and b rows SHALL be stored as projected.

#### Scenario: Conv rows match consecutive M = 1 steps
- **WHEN** the width-5 projection runs on five rows from a conv state S
- **THEN** each row's output equals bitwise that of five M = 1 launches run in order from S, each fed the state the previous one wrote

### Requirement: The width-M GDN input projection keeps the conv state after each token

`gemv_gdn_in_proj_m<M>` SHALL write the conv state after each row m as its own block in the M = 1 state layout. A
runtime that accepts j of the M tokens can then pass block j − 1 as the next step's conv state without recomputing
anything.

#### Scenario: Rolling back after three accepted tokens
- **WHEN** the width-5 projection runs from a conv state S and the runtime accepts three tokens
- **THEN** block 2 equals bitwise the state the third of five chained M = 1 launches from S wrote

### Requirement: A linear stored in 12 bits has a 12-bit width variant

When the plan stores a BF16 linear in the lossless 12-bit form, its width variants SHALL read that form and take the
12-bit GEMV's arguments. Each row SHALL have the bits of the 12-bit M = 1 kernel, which are the BF16 GEMV's bits.
A HyperConnection down linear stored in 12 bits has no width kernel yet: the manifest SHALL list its variants as
`planned` with the 12-bit HyperConnection down kernel's arguments, and the plan SHALL add a note naming each one.

#### Scenario: lm_head at width 5 in 12 bits
- **WHEN** Flash Next is generated with `--bf16-storage bf12 --verify-rows 5`
- **THEN** the manifest lists `gemv_lm_head_m5` as `generated` with the arguments `P`, `table`, `escapes`, `x` and `y`

#### Scenario: HyperConnection down at width 5 in 12 bits
- **WHEN** Flash Next is generated with the default storage (`auto`) and `--verify-rows 5`
- **THEN** the manifest lists `gemv_hc_down_inject_m5` and `gemv_hc_down_final_m5` as `planned` with the 12-bit HyperConnection down kernel's arguments, and the plan has a note for each
- **AND** with `--bf16-storage checkpoint` both are `generated`

### Requirement: The verify MoE layer runs a fixed grid for any distinct-expert count

The width-M router SHALL publish the following:

- each row's top-k ids and weights;
- the distinct experts in ascending id;
- for each distinct expert, the rows that selected it.

The gate/up and down variants SHALL launch a grid sized for U_max, the plan's largest distinct count. Work for distinct
experts beyond the actual count U SHALL exit without reading weights. A launch captured once SHALL therefore be valid
for every U from the experts per token up to U_max.

#### Scenario: Smallest and largest U
- **WHEN** the width-5 layer runs once with five identical rows (U = 10) and once with five rows sharing no expert (U = 50)
- **THEN** both runs use the same grid, and each matches its rows' M = 1 outputs bitwise
