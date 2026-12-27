# Spec Delta

## ADDED Requirements

### Requirement: The MTP input fusion is generated

For a model with an MTP layer, codegen SHALL generate the MTP input: a Gemma RMSNorm of the token's embedding and one
Gemma RMSNorm over all residual streams of the target's hidden state, then `fc_embedding` on the first and
`fc_hidden` on each stream with shared weights, the embedding projection added to every stream. Both projections stay
BF16.

#### Scenario: Flash Next MTP input
- **WHEN** codegen runs for `configs/qwen3.8-flash-next-nvfp4.json`
- **THEN** it generates the MTP input kernels with one norm over 4 x 2,560 values and 2,560 x 2,560 BF16 projections

### Requirement: PLE rows are hashed on the device

For a model with n-gram PLE, codegen SHALL generate a kernel that computes each n-gram head's table row from the device
token history with the same hash as the host: multiply-xor of the current and preceding tokens by the layer
multipliers, past tokens stopping at the previous EOS and padded with EOS. It SHALL copy those rows from the resident
table into the gather's input.

#### Scenario: Hash across an EOS
- **WHEN** the token history before position p holds an EOS two tokens back
- **THEN** the device rows for position p equal the host `PleHash` rows for the same history, with EOS in place of tokens before it

### Requirement: Acceptance runs on the device

Codegen SHALL generate an accept kernel that reads each verify row's draft and the target's per-row result, applies
the greedy or sampled acceptance rule, writes the emitted tokens and their count to a result slot, and advances the
committed position, token history, remaining budget and RNG offset. Random numbers SHALL come from the same Philox
stream as plain sampling, keyed by the seed and offset.

#### Scenario: All drafts accepted at temperature 0
- **WHEN** all four drafts equal the target's argmax at their rows
- **THEN** the accept kernel writes five tokens, the four drafts and row 4's argmax, and advances the position by five

### Requirement: The accepted row's state is selected on the device

Codegen SHALL generate a kernel that copies the recurrent state and conv history of the row the accept kernel chose
into the slot the next round reads, with the row index read from device memory, so a captured graph resumes from it.

#### Scenario: One draft accepted
- **WHEN** the accept kernel records that one draft was accepted
- **THEN** the select kernel copies the state written after verify row 1 into the next round's input slot

### Requirement: Verify rows read their own position

Each per-row launch in a verify pass SHALL read its position from a per-row header that holds the committed position
plus the row index, written on the device before the pass, so the captured graph needs no host update.

#### Scenario: Row positions after an accept
- **WHEN** a round leaves the committed position at 140
- **THEN** the next verify pass's rows read positions 140 to 144

### Requirement: The fused MoE layer takes the shared expert's format

Codegen SHALL generate the fused MoE layer (F9, at M = 1 and at each verify width) for a BF16 shared expert as well as
an MXFP8 one, the routed experts unchanged. The MXFP8 source SHALL stay byte-identical to the source before this change.

#### Scenario: Flash Next MTP layer
- **WHEN** codegen runs for `configs/qwen3.8-flash-next-nvfp4.json` with the MTP layer planned
- **THEN** it generates F9 kernels whose shared expert reads 640 x 2,560 BF16 rows, beside the main layers' unchanged MXFP8 F9 kernels
