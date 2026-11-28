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

### Requirement: The hybrid decode budget counts formats, state and context terms

The hybrid budget SHALL count each linear at its module's format, Gated DeltaNet state read and written, and per step the FP8 KV of the positions the selection returns (min(completed groups, group budget) × compress ratio, plus the trailing tokens) and the scan of each completed group's bf16 indexer key. Resident weights SHALL include every expert copy, the PLE table, the MTP layer, norm and conv filter parameters, and a tied embedding once.

#### Scenario: Flash Next at 32K
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned at a 32768-token context
- **THEN** decode reads 7.338 GB per token context-free and about 7.388 GB at 32K, and resident weights are about 105.4 GB, each within 1% of the checkpoint's header sums

#### Scenario: Short and unaligned contexts
- **WHEN** the context terms are computed for Flash Next at 3, 5, 32,768 and 32,771 tokens
- **THEN** they gather 3, 5, 2,048 and 2,051 tokens and scan 0, 1, 8,192 and 8,192 groups, in each of the 12 sparse-attention layers
