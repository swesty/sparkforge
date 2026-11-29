## ADDED Requirements

### Requirement: Every timed QSA select launch writes a checked output

With `--bench`, each `qsa_index_select` launch, the warm-ups included, SHALL write its own output slot, set to a sentinel first. After timing, outside the timed region, every slot SHALL equal the selection and the counter SHALL be 0.

#### Scenario: The final timed launch skips its write
- **WHEN** the final timed launch writes its selection somewhere other than its slot
- **THEN** the select row fails, naming that launch

#### Scenario: Flash Next
- **WHEN** `verify configs/qwen3.8-flash-next-nvfp4.json --bench` runs on spark-5
- **THEN** every select row says every launch's output was checked
