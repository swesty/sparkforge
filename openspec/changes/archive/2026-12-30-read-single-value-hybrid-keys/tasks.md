## 1. Parser

- [x] 1.1 Confirm each implemented value in the code: SiLU expert MLPs, FP32 Gated DeltaNet state, the model's
  `embed_tokens` in the MTP input, one sparse-attention MTP layer fed by the last layer's streams, and the model's
  rope_theta in the MTP layer's rotary kernel
- [x] 1.2 Add the seven keys to `RawHybrid` and `RawMtp`, and their value rules to `hybrid_errors`

## 2. Tests

- [x] 2.1 The shipped config parses and `sparkforge gaps` lists no unread key for it
- [x] 2.2 Each key set to another value is rejected with a message naming the key and the value, alone and all at once
- [x] 2.3 Absence is accepted where the default is the implemented value; `mamba_ssm_dtype` is required
- [x] 2.4 `cargo test`, `cargo check --features cuda` and `openspec validate --all --strict` pass

No kernel changes, so there is no `sparkforge verify --bench` run.

## 3. Close out

- [x] 3.1 `openspec archive read-single-value-hybrid-keys`, then `openspec validate --specs --strict` passes
