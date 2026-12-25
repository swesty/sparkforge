## MODIFIED Requirements

### Requirement: The QSA select bench reads its keys from DRAM

With `--bench`, after the select bench's setup and before its warm-ups, `verify` SHALL evict L2 by reading 3 x L2 of other memory on the GPU, and SHALL NOT write that memory, so no dirty line of the eviction's own is written back during a timed launch. Launch n, counting the warm-ups, SHALL read key copy n mod copies, so each key read is its copy's first since the eviction or follows a full 3 x L2 rotation.

#### Scenario: One group of keys
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --bench` times the select at context 5, whose key copies fit in L2
- **THEN** every warm-up and timed launch misses L2 on its key sectors

#### Scenario: Setup leaves dirty lines
- **WHEN** setup has just written the key copies and output slots at context 2,051
- **THEN** the eviction's reads push those lines out of L2 before the warm-ups, and the eviction adds no dirty lines of its own
