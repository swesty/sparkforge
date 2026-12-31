## 1. Reference behavior

- [x] 1.1 Load the shipped config through transformers' `Qwen4ExpTextConfig` with each of the five keys null and absent
- [x] 1.2 Check whether vLLM's Flash Next code reads the MTP keys

## 2. Parser

- [x] 2.1 Reject an explicit null for the five keys in `single_value_errors`, leaving `HybridErrors::get` as it is

## 3. Tests

- [x] 3.1 Each of the five keys set to null is rejected by name, alone and all at once
- [x] 3.2 A null hidden-state source is accepted, and a null `mamba_ssm_dtype` is reported as missing
- [x] 3.3 Rotary bases 2^53 and 2^53 + 1 are accepted as equal; 2^53 + 2 is rejected
- [x] 3.4 `cargo test`, `cargo check --features cuda` and `openspec validate --all --strict` pass

## 4. Close out

- [x] 4.1 `openspec archive reject-null-single-value-keys`, then `openspec validate --specs --strict` passes
