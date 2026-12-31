## ADDED Requirements

### Requirement: Hybrid keys with one implemented value are read and checked

Parsing SHALL read `hidden_act`, `mamba_ssm_dtype`, `mtp_use_dedicated_embeddings`, `mtp.hybrid`, `mtp.layer_types`,
`mtp.mtp_use_hidden_state_from_layer` and `mtp.rope_theta`, and MUST fail naming the key and its value when one holds
a value the kernels do not implement. A key MAY be absent only where its absent default is the implemented value, so
`mamba_ssm_dtype` MUST be present.

#### Scenario: Shipped Flash Next config
- **WHEN** `sparkforge gaps` reads `configs/qwen3.8-flash-next-nvfp4.json`
- **THEN** it parses and lists no unread key

#### Scenario: Another MLP activation
- **WHEN** `hidden_act` is `"gelu"`
- **THEN** parsing fails naming `hidden_act` and `"gelu"`

#### Scenario: No recurrent-state dtype
- **WHEN** `mamba_ssm_dtype` is absent
- **THEN** parsing fails naming the missing field

#### Scenario: MTP layer with its own rotary base
- **WHEN** `mtp.rope_theta` differs from the model's rope_theta
- **THEN** parsing fails naming both values
