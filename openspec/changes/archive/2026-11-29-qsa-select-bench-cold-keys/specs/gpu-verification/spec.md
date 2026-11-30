## ADDED Requirements

### Requirement: The QSA select bench reads its keys from DRAM

With `--bench`, after the select bench's setup and before its warm-ups, `verify` SHALL evict L2 by writing 3 x L2 of other bytes. Launch n, counting the warm-ups, SHALL read key copy n mod copies, so each key read is its copy's first since the eviction or follows a full 3 x L2 rotation.

#### Scenario: One group of keys
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --bench` times the select at context 5, whose key copies fit in L2
- **THEN** every warm-up and timed launch misses L2 on its key sectors
