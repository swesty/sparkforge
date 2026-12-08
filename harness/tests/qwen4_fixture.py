"""A tiny Qwen4 MoE checkpoint in ModelOpt's mixed-precision layout, the layout of
`local-inference-lab/Qwen4-35B-A3B-NVFP4` at 2dcbb0bf: NVFP4 routed experts, MXFP8 linear-attention
and attention projections (with KV-cache scales on k_proj and v_proj), the PLE n-gram table as
per-tensor FP8 row shards, plus the vision tower and an MTP layer the text model doesn't load.

`modelopt_qwen4` also writes the same model as a plain BF16 checkpoint holding the expected
dequantized values. Those are computed here in float64 from the codes and scales and rounded once to
float32, then to bfloat16, independently of the harness's reader, so a test comparing the two
checks the reader rather than repeating it.

Scales are stored in a different file from their weights, as nothing guarantees they share one."""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

E2M1_BITS = 4


def e2m1_value(code: int) -> float:
    """E2M1 by its bit fields: 1 sign, 2 exponent (bias 1), 1 mantissa; exponent 0 is subnormal."""
    sign = -1.0 if code & 0b1000 else 1.0
    exp, man = (code >> 1) & 0b11, code & 1
    mag = 0.5 * man if exp == 0 else 2.0 ** (exp - 1) * (1 + man / 2)
    return sign * mag


def to_bf16(x64):
    import torch
    return torch.as_tensor(x64, dtype=torch.float64).to(torch.float32).to(torch.bfloat16)


def tiny_qwen4(tmp_path: Path, words: list[str]) -> Path:
    """A random 4-layer Qwen4 VLM in BF16 (three linear-attention layers then one full-attention
    layer, PLE n-gram embedding on layer 1) with a word-level tokenizer, saved as transformers saves
    it, which is the real checkpoint's naming: per-expert projections and n-gram row shards."""
    import tokenizers
    import torch
    import transformers
    vocab = {"<unk>": 0, "<s>": 1, **{w: i + 2 for i, w in enumerate(sorted(set(words)))}}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", bos_token="<s>",
                                                eos_token="<s>")
    text = dict(
        vocab_size=len(vocab), hidden_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
        head_dim=32, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=8,
        num_experts_per_tok=2, layer_types=["linear_attention"] * 3 + ["full_attention"], hc_count=4, hc_lowrank=16,
        ple_layer_ids=[2], ple_embed_dim=64, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8, split_ngram_parts=4, indexer_n_heads=2, indexer_kv_heads=1,
        indexer_head_dim=32, indexer_budget=2048, indexer_compress_ratio=4, output_gate_type="sigmoid",
        eos_token_id=1, bos_token_id=1, partial_rotary_factor=0.25, max_position_embeddings=512,
        rope_parameters={"mrope_interleaved": True, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.25,
                         "rope_theta": 10000.0, "rope_type": "default"},
        tie_word_embeddings=False, mtp_num_hidden_layers=1)
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                  num_position_embeddings=16, patch_size=4)
    cfg = transformers.Qwen4MoeConfig(text_config=text, vision_config=vision, tie_word_embeddings=False)
    torch.manual_seed(0)
    model = transformers.Qwen4MoeForConditionalGeneration(cfg).to(torch.bfloat16)
    out = tmp_path / "tiny-qwen4"
    model.save_pretrained(out)
    fast.save_pretrained(out)
    return out


def _mxfp8_target(name: str) -> bool:
    return name.endswith((".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight",
                          ".linear_attn.out_proj.weight", ".self_attn.q_proj.weight", ".self_attn.k_proj.weight",
                          ".self_attn.v_proj.weight", ".self_attn.o_proj.weight"))


def modelopt_qwen4(tmp_path: Path, words: list[str]) -> tuple[Path, Path]:
    """(the ModelOpt checkpoint, the plain BF16 checkpoint of its expected dequantized values)."""
    import re

    import torch
    from safetensors.torch import load_file, save_file
    src = tiny_qwen4(tmp_path, words)
    tensors = load_file(str(src / "model.safetensors"))
    cfg = json.loads((src / "config.json").read_text())
    text = cfg["text_config"]
    g = torch.Generator().manual_seed(1234)
    weights, scales, expected, layers = {}, {}, {}, {}

    def fp8_values(shape):
        return (torch.randn(shape, generator=g) * 1.5).to(torch.float8_e4m3fn)

    for name, t in sorted(tensors.items()):
        expert = re.match(r"(.*\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.weight$", name)
        if expert:  # NVFP4: two E2M1 codes per byte, one E4M3 scale per 16, one F32 global scale
            base = name[: -len(".weight")]
            out, cols = t.shape
            codes = torch.randint(0, 16, (out, cols), generator=g, dtype=torch.uint8)
            block = (0.5 + 1.5 * torch.rand((out, cols // 16), generator=g)).to(torch.float8_e4m3fn)
            global_scale = torch.tensor(0.004 + 0.002 * torch.rand((), generator=g).item(), dtype=torch.float32)
            weights[name] = codes[:, 0::2] | (codes[:, 1::2] << E2M1_BITS)
            scales[f"{base}.weight_scale"] = block
            scales[f"{base}.weight_scale_2"] = global_scale
            scales[f"{base}.input_scale"] = torch.tensor(0.01, dtype=torch.float32)
            lut = torch.tensor([e2m1_value(c) for c in range(16)], dtype=torch.float64)
            value = lut[codes.long()] * block.to(torch.float64).repeat_interleave(16, 1) * global_scale.double()
            expected[name] = to_bf16(value)
            layers[expert.group(1)] = {"quant_algo": "NVFP4", "group_size": 16}
        elif _mxfp8_target(name):  # MXFP8: E4M3 values, one E8M0 exponent per 32
            base = name[: -len(".weight")]
            out, cols = t.shape
            values = fp8_values((out, cols))
            exps = torch.randint(121, 124, (out, cols // 32), generator=g, dtype=torch.uint8)
            weights[name] = values
            scales[f"{base}.weight_scale"] = exps
            if base.endswith(".k_proj"):
                scales[f"{base}.k_scale"] = torch.tensor(0.02, dtype=torch.float32)
            if base.endswith(".v_proj"):
                scales[f"{base}.v_scale"] = torch.tensor(0.03, dtype=torch.float32)
            factor = torch.pow(2.0, exps.to(torch.float64) - 127).repeat_interleave(32, 1)
            expected[name] = to_bf16(values.to(torch.float64) * factor)
            layers[base] = {"quant_algo": "MXFP8", "group_size": 32}
        elif ".ngram_embedding.shard_" in name:  # FP8 per tensor: row shards and one scale
            values = fp8_values(tuple(t.shape))
            weights[name] = values
            table = name.split(".shard_")[0]
            scale = torch.tensor([0.0625], dtype=torch.bfloat16)
            scales[f"{table}.weight_scale"] = scale
            expected[name] = to_bf16(values.to(torch.float64) * scale.double())
            layers[table] = {"quant_algo": "FP8"}
        else:
            weights[name] = t
            expected[name] = t
    # An MTP layer, as the real checkpoint stores one; Qwen4MoeForCausalLM doesn't load it.
    mtp = {"mtp.fc_hidden.weight": torch.randn((64, 128), generator=g).to(torch.bfloat16),
           "mtp.pre_fc_norm_hidden.weight": torch.zeros(64, dtype=torch.bfloat16)}
    weights.update(mtp)
    expected.update(mtp)

    qc = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "producer": {"name": "modelopt"},
          "kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"},
          "quantized_layers": dict(sorted(layers.items()))}
    assert len([v for v in layers.values() if v["quant_algo"] == "FP8"]) == 1 and text["split_ngram_parts"] == 4

    quant = tmp_path / "qwen4-modelopt"
    plain = tmp_path / "qwen4-plain"
    for d, files, conf in ((quant, {"model-00001-of-00002.safetensors": weights,
                                    "model-00002-of-00002.safetensors": scales},
                            {**copy.deepcopy(cfg), "quantization_config": qc}),
                           (plain, {"model.safetensors": expected}, copy.deepcopy(cfg))):
        d.mkdir()
        for f in src.iterdir():
            if f.name not in ("model.safetensors", "config.json"):
                shutil.copy(f, d / f.name)
        (d / "config.json").write_text(json.dumps(conf, indent=2))
        weight_map = {}
        for fname, ts in files.items():
            save_file({k: v.contiguous() for k, v in ts.items()}, str(d / fname), metadata={"format": "pt"})
            weight_map.update({k: fname for k in ts})
        if len(files) > 1:
            (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return quant, plain


def rewrite(ckpt: Path, change) -> Path:
    """Applies `change(tensors)` to the checkpoint's tensors in place, keeping each in its file (a
    new tensor goes to the last file) and the index in step."""
    from safetensors.torch import load_file, save_file
    files = sorted(ckpt.glob("*.safetensors"))
    every = {}
    where = {}
    for f in files:
        for k, v in load_file(str(f)).items():
            every[k], where[k] = v, f.name
    change(every)
    by_file = {f.name: {} for f in files}
    for k, v in every.items():
        by_file[where.get(k, files[-1].name)][k] = v
    for name, ts in by_file.items():
        save_file({k: v.contiguous() for k, v in ts.items()}, str(ckpt / name), metadata={"format": "pt"})
    index = ckpt / "model.safetensors.index.json"
    if index.exists():
        index.write_text(json.dumps({"metadata": {}, "weight_map": {k: f for f, ts in by_file.items() for k in ts}}))
    return ckpt


def tiktoken_tokenizer(path: Path) -> Path:
    """A tokenizer laid out like Qwen4's: a byte-level tiktoken vocabulary (`tiktoken.model`; the 256
    bytes, then "ab", "abc" and " a") and no tokenizer.json, with `auto_map` naming a
    `tokenization_qwen4.py` that raises if anything imports it. Ids: "ab abc" is [256, 32, 257]."""
    import base64
    path.mkdir(parents=True, exist_ok=True)
    toks = [bytes([i]) for i in range(256)] + [b"ab", b"abc", b" a"]
    (path / "tiktoken.model").write_text("".join(f"{base64.b64encode(t).decode()} {r}\n" for r, t in enumerate(toks)))
    (path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    (path / "tokenization_qwen4.py").write_text("raise RuntimeError('the checkpoint\\'s tokenizer code ran')\n")
    n = len(toks)
    (path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "Qwen4Tokenizer",
        "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]},
        "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "bos_token": None, "unk_token": None,
        "add_bos_token": False,
        "added_tokens_decoder": {str(n): {"content": "<|endoftext|>", "special": True},
                                 str(n + 1): {"content": "<|im_end|>", "special": True}},
        "pretokenize_regex": "\\s+(?!\\S)|\\s+|\\S+",
    }))
    return path
