## MODIFIED Requirements

### Requirement: The hybrid decode budget counts formats, state and context terms

The hybrid budget SHALL count each linear at its module's format, Gated DeltaNet state read and
written, and per context token the FP8 KV of the selected positions plus the scan of the bf16
indexer keys. Resident weights SHALL include every expert copy, the PLE table, the MTP layer, norm
and conv filter parameters, and a tied embedding once.

#### Scenario: Flash Next at 32K
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned at a 32768-token context
- **THEN** decode reads 7.338 GB per token context-free and about 7.388 GB at 32K, and resident weights are about 105.4 GB, each within 1% of the checkpoint's header sums

## ADDED Requirements

### Requirement: A hybrid plan carries a QSA indexer plan its kernels cover

A hybrid plan SHALL carry `qsa_indexer`: index heads, head dim, compress ratio, group budget (budget / compress ratio), width (budget + compress ratio - 1), rotary dim (the main head dim times the partial rotary factor), maximum groups (max positions / compress ratio), score CTAs (2 per SM) and 256 threads. It SHALL be None when the head dim isn't 128, there is more than one key head, the budget doesn't divide, the group budget exceeds 1,024, or the rotary dim is odd or wider than the head.

#### Scenario: Flash Next
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` is planned
- **THEN** `qsa_indexer` is 4 heads of 128, ratio 4, 512 groups, width 2,051, rotary dim 64, 65,536 groups, 96 CTAs

#### Scenario: Uncovered indexer
- **WHEN** a hybrid config with a 64-wide indexer head is planned
- **THEN** the plan has no `qsa_indexer`
