## MODIFIED Requirements

### Requirement: The QSA select bench runs untimed without memory for its eviction

If the driver has no memory for the select bench's L2 eviction buffer, `verify` SHALL still run every launch, without CUDA timing events, and check every launch's output slot and the counter, report no time for the row and say why, and go on to the next row. Any other error from the eviction SHALL end the run.

#### Scenario: No memory for the eviction buffer
- **WHEN** the eviction buffer's allocation fails with out of memory after the key copies and output slots are allocated
- **THEN** the select row reports its correctness result and no time, its note names the missing eviction buffer, and `verify` goes on to the next row

#### Scenario: No timing without the eviction
- **WHEN** the eviction buffer's allocation fails with out of memory
- **THEN** the row's launches record no CUDA event, so an error from timing cannot skip its slot and counter checks
