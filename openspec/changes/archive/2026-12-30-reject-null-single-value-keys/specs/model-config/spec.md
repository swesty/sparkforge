## ADDED Requirements

### Requirement: An explicit null is not an absent single-value key

Parsing MUST reject an explicit null, naming the key and null, for `hidden_act`, `mtp_use_dedicated_embeddings`,
`mtp.hybrid`, `mtp.layer_types` and `mtp.rope_theta`. transformers refuses a null `hidden_act`, and neither it nor vLLM
reads the MTP keys for `qwen4_exp`, so null is undefined there. A null `mamba_ssm_dtype` SHALL be reported as missing.
Null is the implemented value of `mtp.mtp_use_hidden_state_from_layer`.

#### Scenario: Null for a key that may be absent
- **WHEN** one of the five keys is null
- **THEN** parsing fails naming the key and null, and the gap report lists the key as rejected

#### Scenario: Null recurrent-state dtype
- **WHEN** `mamba_ssm_dtype` is null
- **THEN** parsing fails naming the missing field

#### Scenario: Null hidden-state source
- **WHEN** `mtp.mtp_use_hidden_state_from_layer` is null
- **THEN** the config parses

### Requirement: The MTP rotary base is compared at the planner's precision

`mtp.rope_theta` SHALL be compared with the model's rope_theta as 64-bit floats, the precision the planner stores the
base at. Two integers above 2^53 that round to the same float give the same rotary frequencies and are the same base.

#### Scenario: Bases that round to the same float
- **WHEN** the model's rope_theta is 9007199254740992 and `mtp.rope_theta` is 9007199254740993
- **THEN** the config parses

#### Scenario: Bases one float apart
- **WHEN** the model's rope_theta is 9007199254740992 and `mtp.rope_theta` is 9007199254740994
- **THEN** parsing fails naming both values
