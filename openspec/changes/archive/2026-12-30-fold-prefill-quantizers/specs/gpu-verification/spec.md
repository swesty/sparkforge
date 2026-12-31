# Spec Delta

## MODIFIED Requirements

### Requirement: The MoE prefill bench covers every replayed layer

With `--bench --moe-routes`, `verify` SHALL time each stage at 16,384 tokens: router GEMM, top-k, route table, shared expert, `gate_up` and `down`. The quantizer of x serves both kinds of expert, and its time SHALL count in the shared expert's. Weights are read from DRAM. It SHALL print:
- the routed stages per present layer;
- the sums over the present layers for routed experts, router and top-k, route table, shared expert, and the total;
- vLLM's routed-only bars beside the routed sum.

#### Scenario: All 48 layers
- **WHEN** all 48 route files are present
- **THEN** the bench prints 48 per-layer rows and "MoE ms per 16K prefill" for routed, router, routing, shared and total, with the routed sum beside 1,766 ms (vLLM real text, 36.8 ms × 48) and 1,366 ms (vLLM random tokens)

#### Scenario: One route file
- **WHEN** only `l47.bin` is present
- **THEN** the bench times layer 47 alone and says that the sums cover 1 of 48 layers

## ADDED Requirements

### Requirement: MXFP8 output forms are checked byte for byte

`verify` SHALL run `gdn_prefill_mx8`, `hc_prefill_up_mx8` and `qsa_prefill_attention_mx8` on the chunks it checks their BF16 forms on, splits included, and compare every value and scale with the host quantizer's of the BF16 form's own output. Any byte that differs, any byte written past the chunk, and any different state SHALL fail the form's row. With `--bench` each form SHALL have a row of its own.

#### Scenario: A neighbour's scale
- **WHEN** a form writes the scale of the block beside its own
- **THEN** its row fails with the number of differing bytes

#### Scenario: A row past the chunk
- **WHEN** a form stores the token after the chunk's last
- **THEN** its row fails

#### Scenario: Flash Next at 16,384 tokens on GB10
- **WHEN** `verify --bench --prefill-tokens 16384` runs for Flash Next on spark-5
- **THEN** the three forms pass with no byte different, and each has a time

### Requirement: The merged quantizer is checked against the separate ones

The layer check SHALL compare both outputs of `quant_mx8_fp4_rows_gate` with those of `quant_mx8_rows` and `quant_fp4_rows` on edge values and random finite bit patterns, for a token count that is not a multiple of 8. Any difference, and any byte written past the last token, SHALL fail its row.

#### Scenario: Another scale for the routed experts
- **WHEN** the merged quantizer uses twice the routed experts' `input_scale`
- **THEN** its row fails and gives the number of NVFP4 bytes that differ
