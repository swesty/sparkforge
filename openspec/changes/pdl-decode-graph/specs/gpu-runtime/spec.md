## ADDED Requirements

### Requirement: The Flash Next decode graph captures programmatic edges

`DecodeGraph::capture` SHALL give each launch whose kernel is in `Generated.pdl` a programmatic edge from the previous kernel node. The step's first launch has no predecessor in the graph and SHALL get no edge. Capture SHALL fail unless the graph has exactly one programmatic edge per such launch after the first. `generate --no-pdl` SHALL capture plain edges only. A kernel launched without a programmatic edge SHALL behave as before, because its wait returns at once.

#### Scenario: Edge count
- **WHEN** the Flash Next decode step is captured, with and without `--no-pdl`
- **THEN** the graph has one programmatic edge per listed launch after the first, and none with `--no-pdl`

#### Scenario: Same tokens with and without PDL
- **WHEN** `generate` runs the same prompt greedily with and without `--no-pdl`
- **THEN** the output tokens are identical

#### Scenario: Plain launches
- **WHEN** `verify` launches a decode kernel outside a graph
- **THEN** its results and bitwise replay are those of the kernel without PDL
