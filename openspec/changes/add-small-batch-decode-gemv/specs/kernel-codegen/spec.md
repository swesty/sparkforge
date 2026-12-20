## ADDED Requirements

### Requirement: Width variants are generated from the M = 1 source

Each decode kernel class that has width variants SHALL be generated from one source, with the row count M as a
`constexpr`.

- The M = 1 kernel SHALL be that source's M = 1 instance and keep its current entry name.
- Each verify width SHALL add an entry named after the M = 1 entry with the suffix `_m<M>`, for example
  `gemv_lm_head_m5` or `moe_mixed_gate_up_m8`.

#### Scenario: Width 5 entries
- **WHEN** Flash Next is generated with `--verify-rows 5`
- **THEN** the manifest lists `gemv_gdn_in_proj` and `gemv_gdn_in_proj_m5`, `gemv_lm_head` and `gemv_lm_head_m5`, and `moe_router_m5`, `moe_mixed_gate_up_m5` and `moe_mixed_down_m5`, each `generated`

### Requirement: Every width variant has a manifest entry

Every width variant SHALL have a manifest entry with its grid, block, dynamic shared memory, status and arguments. A
variant whose plan carries a shared-memory note SHALL be `planned` and have no source.

#### Scenario: A variant over the limit
- **WHEN** a width variant's staged activations exceed 101,376 B
- **THEN** its manifest entry is `planned`, names the shared-memory note, and has no source

### Requirement: The shared source keeps M = 1 speed

The M = 1 instance of a shared source SHALL be at most 2% slower than the kernel it replaces, timed by `verify --bench`
on the same GB10 back to back with the parent commit's build.

#### Scenario: lm_head at M = 1
- **WHEN** `verify --bench` runs for Flash Next on spark-5 for the parent commit and then for this change, with no verify widths
- **THEN** `gemv_lm_head`'s GB/s in the second run is at least 98% of the first

### Requirement: Each weight is read once for all rows of a launch

A dense variant SHALL load each weight element from memory once per launch and apply it to all M activation rows.

A routed-expert variant SHALL work from the distinct experts the M rows selected, and SHALL read each distinct expert's
weights once for every row that selected it. The shared expert SHALL be read once for all M rows.

#### Scenario: Shared experts across rows
- **WHEN** the width-5 MoE layer runs on five rows whose top-k sets have 33 distinct experts in a layer
- **THEN** that layer's routed weights are read for 33 experts, not 50

### Requirement: Rows are bitwise invariant in the launch width

For every variant, row m of a width-M launch SHALL be bitwise equal to an M = 1 launch on the same input row, including
the MoE layer's output. This holds whatever the other M − 1 rows contain.

- Row results SHALL NOT depend on reductions across rows.
- The MoE router SHALL select each row's top-k exactly as at M = 1, with the same tie rule.
- The mixed MoE layer SHALL combine each row's experts in that row's slot order, as at M = 1.

#### Scenario: Neighbours do not matter
- **WHEN** row 0 is launched at width 8 once beside seven random rows and once beside seven copies of itself
- **THEN** row 0's output is bitwise identical in both launches and equal to its M = 1 output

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
