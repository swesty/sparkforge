# Spec Delta

## ADDED Requirements

### Requirement: A gap report lists everything the parser can't plan

`sparkforge gaps <config> --json <path>` SHALL write every reason the config can't be planned, not only the first: an unrecognized `model_type`, each rejected or flagged feature, and each unsupported quantization scheme, as records giving the config path, the value and the reason. Ordinary parsing SHALL still fail on the first such reason, as it does today.

#### Scenario: Several problems
- **WHEN** a config has both `kv_lora_rank` and an unsupported `rope_scaling` type
- **THEN** the gap report has a record for each, while ordinary parsing still fails on the first

#### Scenario: Supported model
- **WHEN** `configs/qwen3-30b-a3b.json` is checked
- **THEN** the gap report has no rejection records and lists `qk_norm` as a flagged feature

### Requirement: Config keys the parser doesn't read are reported

The gap report SHALL list every key in `config.json`, including inside `text_config`, that the parser doesn't read and that isn't on a fixed list of keys known not to affect decode (metadata and tokenizer ids, for example). That list SHALL live in the source and be covered by host tests. For an unrecognized `model_type`, the report SHALL list every key no supported family reads.

#### Scenario: Unread softcap
- **WHEN** a config sets `final_logit_softcapping: 30.0` and the parser doesn't read it
- **THEN** the gap report lists `text_config.final_logit_softcapping` with its value

#### Scenario: Shipped configs
- **WHEN** the gap report runs on the configs for Llama 3.1 8B, Qwen3-30B-A3B and Flash Next
- **THEN** it lists no unread keys, each key being read or on the fixed list

#### Scenario: Vision tower
- **WHEN** a config has a `vision_config` section
- **THEN** the report lists it as one out-of-scope record, not one record per key inside it

### Requirement: Each gap record says whether it blocks planning

Every gap record SHALL carry `blocking`. An unrecognized `model_type`, a rejected feature, an unsupported quantization scheme and an unread key SHALL be blocking. A flagged feature the planner supports and an out-of-scope section such as `vision_config` SHALL be informational, and SHALL stay in the report.

#### Scenario: Supported model with informational records
- **WHEN** `configs/qwen3-30b-a3b.json` is checked
- **THEN** its `qk_norm` record is informational and the report has no blocking record

#### Scenario: Text-only model with a vision tower
- **WHEN** a config's only records are an out-of-scope `vision_config` and an unread `text_config.final_logit_softcapping`
- **THEN** the softcap record is blocking and the vision record is informational
