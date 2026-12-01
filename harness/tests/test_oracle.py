import json
from pathlib import Path

import pytest

from sparkforge_harness.oracle import OracleError, check_checkpoint, verify_manifest, write_manifest
from sparkforge_harness.prompts import FIXED, HELD_OUT


def ckpt(tmp_path: Path, cfg: dict, weights: bool = True) -> Path:
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    if weights:
        (tmp_path / "model.safetensors").write_bytes(b"")
    return tmp_path


def test_remote_code_is_refused_by_default(tmp_path):
    p = ckpt(tmp_path, {"model_type": "x", "auto_map": {"AutoModelForCausalLM": "modeling_x.X"}})
    with pytest.raises(OracleError, match="auto_map.*refuses by default"):
        check_checkpoint(p, allow_remote_code=False)


def test_remote_code_nested_in_text_config_is_refused_too(tmp_path):
    p = ckpt(tmp_path, {"text_config": {"auto_map": {"AutoConfig": "c.C"}}})
    with pytest.raises(OracleError, match="auto_map"):
        check_checkpoint(p, allow_remote_code=False)


def test_allowed_remote_code_still_stops_until_the_container_path_exists(tmp_path):
    p = ckpt(tmp_path, {"auto_map": {"AutoModelForCausalLM": "m.M"}})
    with pytest.raises(OracleError, match="container.*not built yet"):
        check_checkpoint(p, allow_remote_code=True)


def test_weights_must_be_safetensors(tmp_path):
    p = ckpt(tmp_path, {"model_type": "llama"}, weights=False)
    (p / "pytorch_model.bin").write_bytes(b"")
    with pytest.raises(OracleError, match="safetensors only"):
        check_checkpoint(p, allow_remote_code=False)


def test_a_multimodal_config_without_auto_map_passes(tmp_path):
    # Inkling 2 Mini's shape: no auto_map anywhere, the language model under text_config.
    cfg = {"model_type": "inkling2_loop", "text_config": {"model_type": "inkling2_loop_text"}, "vision_config": {}}
    assert check_checkpoint(ckpt(tmp_path, cfg), allow_remote_code=False)["model_type"] == "inkling2_loop"


def test_the_manifest_catches_a_changed_or_missing_file(tmp_path):
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference" / "0.safetensors").write_bytes(b"abc")
    (tmp_path / "floor.json").write_text("{}")
    write_manifest(tmp_path, {"checkpoint": "x"})
    assert verify_manifest(tmp_path) == []
    (tmp_path / "reference" / "0.safetensors").write_bytes(b"abd")
    (tmp_path / "floor.json").unlink()
    assert sorted(verify_manifest(tmp_path)) == ["floor.json", "reference/0.safetensors"]


def test_the_prompt_sets_are_distinct():
    assert len(FIXED) >= 4 and len(HELD_OUT) >= 2
    assert not set(FIXED) & set(HELD_OUT)


def tiny_llama(tmp_path: Path) -> Path:
    """A 2-layer random Llama with a word-level tokenizer, built locally (no download)."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    words = sorted({w for t in FIXED + HELD_OUT for w in t.split()})
    vocab = {"<unk>": 0, "<s>": 1, **{w: i + 2 for i, w in enumerate(words)}}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", bos_token="<s>")
    cfg = transformers.LlamaConfig(vocab_size=len(vocab), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    import torch
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg).to(torch.bfloat16)
    out = tmp_path / "tiny"
    model.save_pretrained(out, safe_serialization=True)
    fast.save_pretrained(out)
    return out


def test_the_oracle_records_both_sets_a_floor_and_a_manifest(tmp_path):
    pytest.importorskip("torch")
    from sparkforge_harness.floor import FloorError
    from sparkforge_harness.oracle import run
    model = tiny_llama(tmp_path)
    out = tmp_path / "oracle"
    try:
        manifest = run(model, out, max_tokens=32, device="cpu")
    except FloorError as e:
        pytest.fail(f"sdpa and eager agreed bit for bit on CPU: {e}")
    sets = json.loads((out / "prompts.json").read_text())
    assert len(sets["fixed"]) == len(FIXED) and len(sets["held_out"]) == len(HELD_OUT)
    from safetensors.numpy import load_file  # bf16 files load through torch, so check names only here
    from safetensors import safe_open
    with safe_open(str(out / "reference" / "fixed" / "0.safetensors"), "pt") as f:
        keys = set(f.keys())
    assert {"input_ids", "logits", "hidden.0", "hidden.1", "hidden.2"} <= keys  # embeddings + 2 layers
    assert verify_manifest(out) == []
    assert "reference/held_out/1.safetensors" in manifest["files"] and "floor.json" in manifest["files"]
    floor = json.loads((out / "floor.json").read_text())
    assert floor["runs"] == ["sdpa", "eager"] and len(floor["per_layer_error"]) == 3
