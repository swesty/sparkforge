## ADDED Requirements

### Requirement: A route chunk of any length is the file's tokens in order, repeated

A chunk of T tokens built from a route file, at any T and from a file of any length, SHALL be the file's first T tokens, followed by its first tokens again from the start until there are T, and its rows SHALL count the repeated tokens.

#### Scenario: Files shorter and longer than a chunk
- **WHEN** a route file holds 4,095 tokens, or 16,385
- **THEN** the 4K chunk of the first is its 4,095 tokens and then its token 0, reported as one repeat, and the 16K chunk of the second is its first 16,384 tokens

### Requirement: A route file is checked whole before any expert weights are generated

`verify` SHALL refuse a route file that gives one token the same expert in two slots, or whose routing weight is not finite, when it reads the file and before it generates any expert weights, naming the file, the token and the slot.

#### Scenario: A repeated expert past the first chunk
- **WHEN** token 4,500 of a 5,000-token route file names one expert in two slots, or has a routing weight that is NaN or infinite
- **THEN** `verify` fails naming the token and slot when it parses the file, before any expert weights are generated, although the 4K chunk would not reach that token

### Requirement: A gate_up block of scale zero follows the quantizer's underflow rule

The quantizer stores scale byte 0 only for a block whose scale, amax / 6 / `input_scale`, is at most 2^-10, and writes zero codes there. In a block of scale byte 0 the `gate_up` check SHALL fail any nonzero code, and SHALL compare a reference value with 6 x 2^-10 x `input_scale`, the largest such a block holds.

#### Scenario: Blocks of scale zero
- **WHEN** at `input_scale` 1 a block of [0.012, 0, ...] is stored with scale byte 0 and code 7, and a block of [0.003, 0, ...] with scale byte 0 and zero codes, as the quantizer stores it
- **THEN** the first fails, whatever columns are checked, even when code 7 is in a column that is not checked, and the second passes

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
- **WHEN** a timed stage runs, every launch of its iteration n reading copy n mod c of the expert table
- **THEN** c is the fewest copies for which, in every timed stage (`gate_up` alone; `down` alone, one launch per N group; and `gate_up` then `down`), the launches between two runs of one launch on one copy read at least 3 x L2 bytes of expert weights and scales, c x the stage's bytes less that launch's own, since a launch's blocks have no fixed order and may read one expert last in one run and first in the next

#### Scenario: 82 experts
- **WHEN** a chunk's routes touch 82 Flash Next experts (`gate_up` reads 151,142,400 bytes a launch, `down` 75,571,200 over its N groups)
- **THEN** the bench rotates over 2 copies: with one copy nothing is certain to run between two runs of the single `gate_up` launch, and 83 or more experts need 2 as well

#### Scenario: Ten experts
- **WHEN** every token routes to the same ten Flash Next experts (`down` reads 9,216,000 bytes over 10 N groups at 16K and 4 at 4K)
- **THEN** the bench rotates over 9 copies: between two runs of one `down` launch on one copy the others read 82,944,000 bytes less that launch's own 921,600 at 16K (2,304,000 at 4K), at least 3 x 24 MiB, where 8 copies would read less

#### Scenario: Cost of a fixed order
- **WHEN** the bench runs on a chunk
- **THEN** a row gives the time of the ordered `down` with its combine and its ratio to the atomic `down`, and the per-layer ms stays the atomic path's
