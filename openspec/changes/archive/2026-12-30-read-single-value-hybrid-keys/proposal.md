# Read the hybrid keys that have one implemented value

## Why

`sparkforge gaps` lists seven keys in Flash Next's `text_config` that the parser never reads: `hidden_act`,
`mamba_ssm_dtype`, `mtp_use_dedicated_embeddings`, `mtp.hybrid`, `mtp.layer_types`,
`mtp.mtp_use_hidden_state_from_layer` and `mtp.rope_theta`. Each can change the math, and the kernels implement only
one value of each. A config that sets another value is planned as if it held the implemented one, and nothing says so.

## What Changes

- Parsing reads the seven keys. Each accepts the value the code implements and fails, naming the key and the value,
  on any other.
- A key may be absent only where its absent default is the implemented value. `mamba_ssm_dtype` must be present:
  vLLM keeps the state cache at the model dtype (BF16) without it, and the Gated DeltaNet state here is FP32.
- The gap report then lists no unread key for Flash Next.

No kernel or engine code changes, so decode and prefill are unaffected and there is no GB10 run.

## Non-goals

- Implementing any other value of these keys (a GELU MLP, a BF16 recurrent state, dedicated MTP embeddings).
- Reading `hidden_act` for the dense families.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-config`: one added requirement for the seven keys.

## Impact

`src/config.rs` (`RawHybrid`, `RawMtp`, `hybrid_errors`), `tests/gaps.rs`, `tests/allow_gaps.rs`.
