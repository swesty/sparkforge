## ADDED Requirements

### Requirement: The draft head has its own kernels and no decode stage reads them

A plan with a draft head SHALL generate `gemv_lm_head_draft` and `gemv_lm_head_draft_m<M>` for each planned width, from
the dense NVFP4 GEMV's template and with its arguments. Adding them SHALL NOT change the source of any other kernel. No
kernel that decides an emitted token SHALL read the copy: the decode program SHALL bind `gemv_lm_head` with the option
as without it.

#### Scenario: Flash Next manifest
- **WHEN** Flash Next is generated with `--draft-head --verify-rows 2,8`
- **THEN** the manifest adds exactly `gemv_lm_head_draft`, `gemv_lm_head_draft_m2` and `gemv_lm_head_draft_m8`, all
  `generated`, to the manifest made with `--verify-rows 2,8` alone

#### Scenario: Decode does not use the copy
- **WHEN** the decode program is built from a plan with a draft head
- **THEN** no command launches a `gemv_lm_head_draft` kernel or binds one of the copy's buffers
