## ADDED Requirements

### Requirement: MoE configs record whether top-k weights are renormalized

The parser SHALL set `Moe.norm_topk_prob` from the config's `norm_topk_prob` when present. Absent, it SHALL be true for hybrid (Qwen3.8 Flash Next) and `qwen3_next` configs, as vLLM defaults it, and false otherwise (HF's default). Mixtral SHALL always be true, since it applies softmax over the selected logits.

#### Scenario: Flash Next without the field
- **WHEN** `configs/qwen3.8-flash-next-nvfp4.json` (no `norm_topk_prob`) is parsed
- **THEN** `norm_topk_prob` is true

#### Scenario: Qwen3-30B-A3B
- **WHEN** `configs/qwen3-30b-a3b.json` (`"norm_topk_prob": true`, as on the Hub) is parsed
- **THEN** `norm_topk_prob` is true
