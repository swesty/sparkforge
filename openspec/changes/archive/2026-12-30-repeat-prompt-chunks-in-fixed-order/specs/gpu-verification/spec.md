## ADDED Requirements

### Requirement: A prompt chunk repeats exactly when the experts' rows are added in a fixed order

A GPU test SHALL run the same prompt chunk repeatedly on a random model with its routed experts on, in the atomic and in the ordered combine mode. In the ordered mode every run SHALL leave the same bits in the logits, the decode state, the position and the token history. For runs that differ, the test SHALL print the first MoE stage whose rows differ and whether its input already did. The engine SHALL use the atomic mode unless a caller picks the other.

#### Scenario: Fixed order
- **WHEN** prompts of 100, 1,024 and 4,096 tokens run ten times each in the ordered mode, captured as a graph and launched stage by stage
- **THEN** every run leaves the bits that the first one did

#### Scenario: Order of finishing
- **WHEN** a run in the atomic mode leaves other bits than the first
- **THEN** the test prints the first MoE stage whose input or output rows differ, and does not fail

## MODIFIED Requirements

### Requirement: The grouped prefill bench reports per-layer time against its floor

With `--bench` and `--moe-routes`, `verify` SHALL time the quantizer, `gate_up`, the atomic `down` path, and the ordered `down` with its combine on each chunk, reading the experts from DRAM. It SHALL report:
- per-layer ms;
- the layer's weight floor: the touched experts' weight and scale bytes over the target's measured DRAM bandwidth;
- TFLOP/s for `gate_up` and for `down` separately, from routed rows (padding not counted), against the 498 TFLOP/s peak.

#### Scenario: Flash Next 16K chunk on GB10
- **WHEN** `verify --bench --moe-routes` runs for Flash Next on spark-5
- **THEN** it prints the 16K chunk's per-layer ms beside its weight floor, and `gate_up` and `down` TFLOP/s on separate rows

#### Scenario: Experts not reread from L2
- **WHEN** a timed stage's touched expert bytes, less one expert's, are fewer than 3 x L2
- **THEN** the launches rotate over the fewest copies of the expert table, counted from the stage that reads least (`down`), for which the bytes read between two reads of one expert in one copy (the copies' launch bytes less that expert's own) are at least 3 x L2, so no timed launch reads an expert copy the previous 3 x L2 bytes of reads left in L2

#### Scenario: 82 experts
- **WHEN** a chunk's routes touch 82 Flash Next experts (`down` reads 75,571,200 bytes a launch, over 3 x 24 MiB)
- **THEN** the bench rotates over 2 copies, since one copy leaves only the other 81 experts' 74,649,600 bytes between two reads of an expert; 83 experts need 1

#### Scenario: Ten experts
- **WHEN** every token routes to the same ten Flash Next experts (`down` reads 9,216,000 bytes a launch)
- **THEN** the bench rotates over 9 copies: between two reads of one expert in one copy, a stage reads the rest of that launch, 8 whole launches and the start of the next, 9 launches' bytes less that expert's (`down`: 82,944,000 - 921,600 bytes), so `gate_up`, `down` and the whole layer each read at least 3 x 24 MiB there

#### Scenario: Cost of a fixed order
- **WHEN** the bench runs on a chunk
- **THEN** a row gives the time of the ordered `down` with its combine and its ratio to the atomic `down`, and the per-layer ms stays the atomic path's
