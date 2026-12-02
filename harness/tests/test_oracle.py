import json
from pathlib import Path

import pytest

from sparkforge_harness.oracle import (OracleError, check_checkpoint, check_outputs, check_transformers,
                                       verify_manifest, write_manifest)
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


def run_oracle(model: Path, out: Path, judge: Path, **kw) -> dict:
    from sparkforge_harness.floor import FloorError
    from sparkforge_harness.oracle import run
    try:
        return run(model, out, judge, device="cpu", **kw)
    except FloorError as e:
        if "bit-identical" in str(e):
            pytest.fail(f"sdpa and eager agreed bit for bit on CPU: {e}")
        raise


def snapshot(*dirs: Path) -> dict:
    return {str(p): p.read_bytes() for d in dirs for p in sorted(d.rglob("*")) if p.is_file()}


def test_the_oracle_splits_fixed_and_held_out_sets_with_a_floor_and_manifests(tmp_path):
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    out, judge = tmp_path / "oracle", tmp_path / "judge"
    manifest = run_oracle(model, out, judge, max_tokens=32)
    from safetensors import safe_open  # bf16 files load through torch, so check names only here
    with safe_open(str(out / "reference" / "fixed" / "0.safetensors"), "pt") as f:
        keys = set(f.keys())
    assert {"input_ids", "logits", "hidden.0", "hidden.1", "hidden.2"} <= keys  # embeddings + 2 layers
    assert verify_manifest(out) == [] and verify_manifest(judge) == []
    assert "floor.json" in manifest["files"] and "reference/fixed/3.safetensors" in manifest["files"]
    floor = json.loads((out / "floor.json").read_text())
    assert floor["runs"] == ["sdpa", "eager"] and len(floor["per_layer_error"]) == 3
    # Nothing held out is reachable from --out: not its token ids, not its references.
    assert json.loads((out / "prompts.json").read_text()).keys() == {"fixed"}
    assert len(json.loads((out / "prompts.json").read_text())["fixed"]) == len(FIXED)
    assert not any("held_out" in str(p) for p in out.rglob("*"))
    held = json.loads((judge / "prompts.json").read_text())
    assert held.keys() == {"held_out"} and len(held["held_out"]) == len(HELD_OUT)
    judge_manifest = json.loads((judge / "manifest.json").read_text())
    assert judge_manifest["run"] == manifest["run"] and judge_manifest["set"] == "held_out"
    assert sorted(judge_manifest["files"]) == ["prompts.json"] + [
        f"reference/held_out/{n}.safetensors" for n in range(len(HELD_OUT))]
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []  # no staging left


@pytest.mark.parametrize("judge", ["oracle", "oracle/judge", "."])
def test_the_judge_directory_may_not_overlap_the_agent_directory(tmp_path, judge):
    with pytest.raises(OracleError, match="judge-out"):
        check_outputs(tmp_path / "oracle", tmp_path / judge)


def test_the_oracle_wont_replace_a_directory_that_isnt_a_bundle(tmp_path):
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "notes.txt").write_text("keep me")
    with pytest.raises(OracleError, match="isn't an oracle bundle"):
        check_outputs(tmp_path / "home", tmp_path / "judge")


def test_a_failed_retry_leaves_the_last_bundle_intact(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import transformers
    model = tiny_llama(tmp_path)
    out, judge = tmp_path / "oracle", tmp_path / "judge"
    run_oracle(model, out, judge, max_tokens=32)
    before = snapshot(out, judge)

    def corrupt_shard(*a, **k):
        raise OSError("model.safetensors: header is corrupt")
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", corrupt_shard)
    with pytest.raises(OracleError, match="couldn't load"):
        run_oracle(model, out, judge, max_tokens=16)  # the tokenizer loads; the weights don't
    assert snapshot(out, judge) == before
    assert verify_manifest(out) == [] and verify_manifest(judge) == []
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_a_successful_retry_replaces_the_bundle(tmp_path):
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    out, judge = tmp_path / "oracle", tmp_path / "judge"
    run_oracle(model, out, judge, max_tokens=32)
    manifest = run_oracle(model, out, judge, max_tokens=8)
    assert manifest["max_tokens"] == 8 and verify_manifest(out) == [] and verify_manifest(judge) == []
    assert all(len(ids) <= 8 for ids in json.loads((out / "prompts.json").read_text())["fixed"])


def test_a_nan_in_the_floor_run_publishes_nothing(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import sparkforge_harness.oracle as oracle
    real = oracle.forward_dump

    def nan_in_eager(model, ids, path):
        t = real(model, ids, path)
        if "floor" in path.parts:
            t["logits"][0, 0] = float("nan")  # a scored row: position 0 predicts token 1
        return t
    monkeypatch.setattr(oracle, "forward_dump", nan_in_eager)
    model = tiny_llama(tmp_path)
    out, judge = tmp_path / "oracle", tmp_path / "judge"
    with pytest.raises(OracleError, match="non-finite"):
        run_oracle(model, out, judge, max_tokens=32)
    assert not out.exists() and not judge.exists()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


@pytest.mark.parametrize("version,ok", [("4.46.3", False), ("4.55.4", False), ("4.56.0", True),
                                        ("4.57.0.dev0", True), ("5.25.0", True)])
def test_transformers_older_than_the_dtype_keyword_is_refused(version, ok):
    if ok:
        check_transformers(version)
    else:
        with pytest.raises(OracleError, match="older than the oracle's minimum 4.56"):
            check_transformers(version)


def test_the_declared_transformers_minimum_matches_the_oracle_check():
    import re
    pyproject = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    lo = re.search(r'"transformers>=([0-9.]+)"', pyproject).group(1)
    from sparkforge_harness.oracle import MIN_TRANSFORMERS
    assert tuple(int(x) for x in lo.split(".")[:2]) == MIN_TRANSFORMERS
