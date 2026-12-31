# Reject an explicit null for five Flash Next keys

## Why

Seven Flash Next keys have one implemented value, and the parser rejects any other. For five of them (`hidden_act`,
`mtp_use_dedicated_embeddings`, `mtp.hybrid`, `mtp.layer_types`, `mtp.rope_theta`) an explicit null was read as an
absent key, and nothing said whether that was right.

It is not. Checked against transformers `ecff27c` by loading the shipped config through its `Qwen4ExpTextConfig` with
one key changed at a time:

- `hidden_act: null` fails ("expected str, got NoneType"). An absent `hidden_act` loads as `"silu"`.
- The four MTP keys load as null, but transformers has no code that reads them for `qwen4_exp`. vLLM `b923a4f` takes the
  same config class and doesn't read them either.
- transformers' sibling type `qwen4_moe` does read `mtp.layer_types`: absent, it defaults to full attention for each MTP
  layer, while an explicit null stays null. The two are not the same there either.

So one null is refused by the reference, and the other four have no defined meaning.

The spec also said `mtp.rope_theta` must equal the model's rope_theta without giving a precision. The parser compares
them as 64-bit floats, so 2^53 and 2^53 + 1 pass as equal.

## What Changes

- Parsing and the gap report reject an explicit null for the five keys, naming the key and null.
- The spec states that rule, and that the two rotary bases are compared as 64-bit floats. That comparison doesn't
  change: `ModelSpec` stores rope_theta as the same type, so bases that round alike give the same frequencies.

No kernel or engine code changes, and the shipped config sets none of the five to null, so there is no GB10 run.

## Non-goals

- How null is read for any other key.
- Implementing another value of any of the seven keys.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-config`: two added requirements, on explicit nulls and on the rotary base comparison.

## Impact

`src/config.rs` (`HybridErrors`, `single_value_errors`), `tests/gaps.rs`.
