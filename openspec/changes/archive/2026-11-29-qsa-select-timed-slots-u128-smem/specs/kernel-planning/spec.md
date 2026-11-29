## MODIFIED Requirements

### Requirement: A hybrid plan carries a QSA indexer plan its kernels cover

A hybrid plan SHALL carry `qsa_indexer`: index heads, head dim, compress ratio, group budget (budget / ratio), width (budget + ratio - 1), rotary dim, max groups, score CTAs (2 per SM), 256 threads and the select kernel's static shared memory. It SHALL be None when the head dim isn't 128, there are several key heads, the budget doesn't divide, the group budget exceeds 1,024, the rotary dim is odd or too wide, or that memory exceeds min(48 KiB, the target's per-block limit).

#### Scenario: Flash Next
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `qsa_indexer` is 4 heads of 128, ratio 4, 512 groups, width 2,051, rotary dim 64, 65,536 groups, 96 CTAs, and the select kernel declares 39,956 B of shared memory

#### Scenario: Uncovered indexer
- **WHEN** a hybrid config with a 64-wide indexer head is planned
- **THEN** the plan has no `qsa_indexer`

#### Scenario: Select kernel past the shared-memory limit
- **WHEN** Flash Next is planned for a target with 16 KiB per block, or with 24 index heads (50,196 B) on GB10
- **THEN** the plan has no `qsa_indexer`, a note gives the bytes and the limit, and both indexer kernels stay planned

#### Scenario: Dimensions past u64
- **WHEN** the select kernel's shared memory is computed for 2^31 index heads of dim 2^31
- **THEN** it is 2^64 + 37,908 B in debug and release builds, with no panic, and over the limit
