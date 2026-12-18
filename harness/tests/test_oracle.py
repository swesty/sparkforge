import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import uuid
import zipfile
from pathlib import Path

import pytest

import sparkforge_harness.gpu as gpu
import sparkforge_harness.oracle as oracle
from sparkforge_harness.oracle import (FORMAT, OracleError, check_checkpoint, check_held_out_path, check_outputs,
                                       check_transformers, commit, verify_manifest, write_manifest)
from sparkforge_harness.prompts import FIXED, PromptError, load_held_out
from sparkforge_harness.provenance import checkpoint_identity

REAL_USES_GPU = oracle._uses_gpu  # before conftest makes every test check the GPU

HARNESS = Path(__file__).resolve().parent.parent
REPO = HARNESS.parent

# Held-out texts for tests only. Production held-out prompts come from the judge's own file.
TEST_HELD_OUT = [
    "The ferry timetable changed in winter, and the island school started an hour later because of it.",
    "for row in table:\n    if row.total > limit:\n        flagged.append(row.id)\n",
]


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


def held_out_file(tmp_path: Path, texts=TEST_HELD_OUT) -> Path:
    """The judge's held-out file, in storage outside the repository and the output directories."""
    d = tmp_path / "judge-store"
    d.mkdir(exist_ok=True)
    f = d / "held_out.json"
    f.write_text(json.dumps(texts))
    return f


def test_held_out_prompts_load_from_the_judges_file(tmp_path):
    assert load_held_out(held_out_file(tmp_path)) == TEST_HELD_OUT
    for bad in ([], ["ok", ""], {"held_out": ["x"]}, [FIXED[0]]):
        with pytest.raises(PromptError):
            load_held_out(held_out_file(tmp_path, bad))


def test_the_package_has_no_held_out_set():
    import sparkforge_harness.prompts as prompts
    assert not hasattr(prompts, "HELD_OUT") and len(FIXED) >= 4


@pytest.mark.parametrize("inside", [REPO / "Cargo.toml", HARNESS / "pyproject.toml",
                                    Path(oracle.__file__)])
def test_a_held_out_file_in_the_checkout_or_package_is_refused(tmp_path, inside):
    with pytest.raises(OracleError, match="inside"):
        check_held_out_path(inside, tmp_path / "out", tmp_path / "judge")


def test_a_held_out_file_in_another_sparkforge_checkout_is_refused(tmp_path):
    other = tmp_path / "other-checkout"
    (other / "harness" / "src" / "sparkforge_harness").mkdir(parents=True)
    f = other / "notes" / "held.json"
    f.parent.mkdir()
    f.write_text("[]")
    with pytest.raises(OracleError, match="sparkforge checkout"):
        check_held_out_path(f, tmp_path / "out", tmp_path / "judge")


@pytest.mark.parametrize("where", ["out", "judge"])
def test_a_held_out_file_in_an_output_directory_is_refused(tmp_path, where):
    f = tmp_path / where / "held.json"
    f.parent.mkdir()
    f.write_text("[]")
    with pytest.raises(OracleError, match="inside --"):
        check_held_out_path(f, tmp_path / "out", tmp_path / "judge")


# Fingerprints of the held-out prompts an earlier revision shipped in prompts.py: SHA-256 prefixes of
# 6-word shingles, so the texts themselves aren't repeated here. Those texts are public now and must
# never be used as held-out prompts again; this test keeps them out of the source and the wheel.
OLD_HELD_OUT_SHINGLES = {
    "89f97ced1651e78f", "782c94794b7d89bd", "7817255374911c8c", "8249240854c691d7", "b8b733ae4c54ba41",
    "a8a6af21f8d90b76", "4fb3b43a21974cf5", "66a2e9def194669d", "0a005c513e756186", "aa29bdf9f4116a2f",
    "1ff0a9c18ee55940", "18667371ca17e812", "d33c421f2e4f31ca", "fe41146d38d66b93", "9cc68d09f4305352",
    "ccff696248348240", "fe58189438e8bad1", "5d3cc8f5bc89a64b",
}


def leaks(text: str, markers: list[str]) -> list[str]:
    """What in `text` is held out: an old held-out shingle, a marker string, or a HELD_OUT list."""
    found = [m for m in markers if m in text]
    words = text.split()
    found += [f"old held-out shingle at word {i}" for i in range(len(words) - 5)
              if hashlib.sha256(" ".join(words[i:i + 6]).encode()).hexdigest()[:16] in OLD_HELD_OUT_SHINGLES]
    if "HELD_OUT = [" in text:
        found.append("a HELD_OUT list")
    return found


def source_files() -> dict[str, str]:
    """Every file git tracks or would track in the checkout (tracked and untracked, not ignored)."""
    try:
        names = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                               check=True, capture_output=True).stdout.decode().split("\0")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git isn't available to list the checkout")
    out = {}
    for n in filter(None, names):
        p = REPO / n
        if p.is_file() and p.stat().st_size < 4 << 20:
            out[n] = p.read_bytes().decode("utf-8", "replace")
    return out


def test_no_held_out_prompt_or_token_id_is_in_the_source_tree_or_the_wheel(tmp_path):
    pytest.importorskip("torch")
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv isn't available to build the wheel")
    # A run with a fresh held-out prompt: neither its text nor its token ids may land in the checkout.
    marker = "held out " + " ".join(uuid.uuid4().hex[i:i + 4] for i in range(0, 32, 4))
    texts = [marker, TEST_HELD_OUT[1]]
    model = tiny_llama(tmp_path, extra_words=marker.split())
    out, judge = tmp_path / "oracle", tmp_path / "judge"
    run_oracle(model, out, judge, held_out_file(tmp_path, texts), max_tokens=32)
    held_ids = json.loads((judge / "prompts.json").read_text())["held_out"]
    markers = [marker, json.dumps(held_ids), json.dumps(held_ids[0])]
    assert not any(m in (out / "prompts.json").read_text() for m in markers[1:])

    this_test = str(Path(__file__).resolve().relative_to(REPO))
    found = {n: f for n, text in source_files().items() if n != this_test and (f := leaks(text, markers))}
    assert found == {}

    dist = tmp_path / "dist"
    subprocess.run([uv, "build", "--wheel", "--quiet", "--out-dir", str(dist), str(HARNESS)], check=True,
                   capture_output=True)
    (wheel,) = dist.glob("*.whl")
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        assert "sparkforge_harness/prompts.py" in names
        found = {n: f for n in names if (f := leaks(z.read(n).decode("utf-8", "replace"), markers))}
    assert found == {}


def word_tokenizer(extra_words=()):
    """A word-level tokenizer over every word of the fixed and test held-out prompts, and its vocabulary."""
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    words = sorted({w for t in FIXED + TEST_HELD_OUT for w in t.split()} | set(extra_words))
    vocab = {"<unk>": 0, "<s>": 1, **{w: i + 2 for i, w in enumerate(words)}}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    return transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", bos_token="<s>"), vocab


def tiny_llama(tmp_path: Path, extra_words=()) -> Path:
    """A 2-layer random Llama with a word-level tokenizer, built locally (no download)."""
    transformers = pytest.importorskip("transformers")
    fast, vocab = word_tokenizer(extra_words)
    cfg = transformers.LlamaConfig(vocab_size=len(vocab), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    import torch
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg).to(torch.bfloat16)
    out = tmp_path / "tiny"
    model.save_pretrained(out, safe_serialization=True)
    fast.save_pretrained(out)
    return out


def run_oracle(model: Path, out: Path, judge: Path, held: Path, **kw) -> dict:
    from sparkforge_harness.floor import FloorError
    from sparkforge_harness.oracle import run
    try:
        return run(model, out, judge, held, device="cpu", **kw)
    except FloorError as e:
        if "bit-identical" in str(e):
            pytest.fail(f"sdpa and eager agreed bit for bit on CPU: {e}")
        raise


def snapshot(*dirs: Path) -> dict:
    return {str(p): p.read_bytes() for d in dirs for p in sorted(d.rglob("*")) if p.is_file()}


def no_staging_left(parent: Path) -> bool:
    return [p.name for p in parent.iterdir() if p.name.startswith(".")] == []


def test_the_oracle_splits_fixed_and_held_out_sets_with_a_floor_and_manifests(tmp_path):
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    out, judge = tmp_path / "oracle", tmp_path / "judge"
    manifest = run_oracle(model, out, judge, held_out_file(tmp_path), max_tokens=32)
    from safetensors import safe_open  # bf16 files load through torch, so check names only here
    with safe_open(str(out / "reference" / "fixed" / "0.safetensors"), "pt") as f:
        keys = set(f.keys())
    assert {"input_ids", "logits", "hidden.0", "hidden.1", "hidden.2"} <= keys  # embeddings + 2 layers
    assert verify_manifest(out) == [] and verify_manifest(judge) == []
    assert "floor.json" in manifest["files"] and "reference/fixed/3.safetensors" in manifest["files"]
    assert manifest["format"] == FORMAT and manifest["set"] == "fixed"
    assert manifest["checkpoint_identity"] == checkpoint_identity(model)
    floor = json.loads((out / "floor.json").read_text())
    assert floor["runs"] == ["sdpa", "eager"] and len(floor["per_layer_error"]) == len(floor["per_layer_rel_rms"]) == 3
    # Nothing held out is reachable from --out: not its token ids, not its references.
    assert json.loads((out / "prompts.json").read_text()).keys() == {"fixed"}
    assert len(json.loads((out / "prompts.json").read_text())["fixed"]) == len(FIXED)
    assert not any("held_out" in str(p) for p in out.rglob("*"))
    held = json.loads((judge / "prompts.json").read_text())
    assert held.keys() == {"held_out"} and len(held["held_out"]) == len(TEST_HELD_OUT)
    judge_manifest = json.loads((judge / "manifest.json").read_text())
    assert judge_manifest["run"] == manifest["run"] and judge_manifest["set"] == "held_out"
    assert sorted(judge_manifest["files"]) == ["prompts.json"] + [
        f"reference/held_out/{n}.safetensors" for n in range(len(TEST_HELD_OUT))]
    assert no_staging_left(tmp_path)


def refuse_network(monkeypatch) -> list:
    """Record, then refuse, every name lookup and every IP connection made from here on."""
    import socket
    attempts = []

    def lookup(host, *a, **k):
        attempts.append(("getaddrinfo", host))
        raise socket.gaierror(socket.EAI_NONAME, "network refused by the test")

    def connect(self, address, *a, **k):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            attempts.append(("connect", address))
            raise OSError("network refused by the test")
        return real_connect(self, address, *a, **k)

    def connect_ex(self, address, *a, **k):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            attempts.append(("connect_ex", address))
            return 111  # ECONNREFUSED
        return real_connect_ex(self, address, *a, **k)
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    return attempts


def test_the_reference_is_plain_transformers_with_no_hub_kernels_and_no_network(tmp_path, monkeypatch):
    """transformers 5 swaps in Hugging Face Hub kernels unless told not to (USE_HUB_KERNELS defaults to
    YES), which on CUDA downloads code at load time. The oracle must turn that off itself, whatever
    the environment says, and load only local files."""
    pytest.importorskip("torch")
    import transformers
    model_dir = tiny_llama(tmp_path)
    monkeypatch.setenv("USE_HUB_KERNELS", "YES")
    calls, models = {}, []
    real_model = transformers.AutoModelForCausalLM.from_pretrained
    real_tok = transformers.AutoTokenizer.from_pretrained

    def spy_model(*a, **k):
        calls["model"] = k
        models.append(real_model(*a, **k))
        return models[-1]

    def spy_tok(*a, **k):
        calls["tokenizer"] = k
        return real_tok(*a, **k)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", spy_model)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", spy_tok)
    attempts = refuse_network(monkeypatch)
    run_oracle(model_dir, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    # Every attempt is recorded before it is refused, so a loader that catches the error and then
    # finishes from local files still fails here.
    assert attempts == []
    assert calls["model"]["use_kernels"] is False
    assert calls["model"]["local_files_only"] is True and calls["tokenizer"]["local_files_only"] is True
    assert getattr(models[0], "use_kernels", False) is False


def spy_loader(monkeypatch, before=None) -> list:
    """Records every model load's keyword arguments, and its model, around the real loader."""
    import transformers
    real = transformers.AutoModelForCausalLM.from_pretrained
    loads = []

    def spy(*a, **k):
        loads.append({"kwargs": k})
        if before:
            before()
        got = real(*a, **k)
        loads[-1]["model"] = got[0] if isinstance(got, tuple) else got
        return got
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", spy)
    return loads


def declare_quantization(model_dir: Path, qc: dict) -> Path:
    cfg = json.loads((model_dir / "config.json").read_text())
    cfg["quantization_config"] = qc
    (model_dir / "config.json").write_text(json.dumps(cfg))
    return model_dir


def fp8_llama(tmp_path: Path) -> Path:
    """tiny_llama with every projection stored as block FP8 (`quant_method` fp8, the DeepSeek-style
    layout: float8_e4m3fn weights and one float32 `weight_scale_inv` per 128x128 block)."""
    import torch
    from safetensors.torch import load_file, save_file
    model = tiny_llama(tmp_path)
    tensors = load_file(str(model / "model.safetensors"))
    for k in [k for k in tensors if k.endswith("proj.weight")]:
        w = tensors[k].float()
        scale = w.abs().max() / 448.0  # one block: every tiny matrix is smaller than 128x128
        tensors[k] = (w / scale).to(torch.float8_e4m3fn)
        tensors[k.replace(".weight", ".weight_scale_inv")] = scale.reshape(1, 1)
    save_file(tensors, str(model / "model.safetensors"), metadata={"format": "pt"})
    return declare_quantization(model, {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
                                        "weight_block_size": [128, 128]})


@pytest.mark.parametrize("qc, override, record", [
    (None, None, None),
    ({"quant_method": "fp8", "weight_block_size": [128, 128]}, "FineGrainedFP8Config",
     {"quant_method": "fp8", "weights": "dequantized to bfloat16 by transformers' fp8 quantizer"}),
    ({"quant_method": "mxfp4"}, "Mxfp4Config",
     {"quant_method": "mxfp4", "weights": "dequantized to bfloat16 by transformers' mxfp4 quantizer"}),
])
def test_how_each_quantization_loads(qc, override, record):
    transformers = pytest.importorskip("transformers")
    kwargs, got = oracle.quantization_plan({} if qc is None else {"quantization_config": qc}, transformers)
    assert got == record
    if override is None:
        assert kwargs == {}
    else:
        assert type(kwargs["quantization_config"]).__name__ == override
        assert kwargs["quantization_config"].dequantize is True


@pytest.mark.parametrize("method", ["nvfp4", "eetq", "fbgemm_fp8", "compressed-tensors", "gptq"])
def test_a_quantizer_that_cant_dequantize_is_refused(method):
    transformers = pytest.importorskip("transformers")
    with pytest.raises(OracleError, match=f"{method}.*plain modules"):
        oracle.quantization_plan({"quantization_config": {"quant_method": method}}, transformers)


BNB_4BIT = {"quant_method": "bitsandbytes", "load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": "bfloat16"}
BNB_8BIT = {"quant_method": "bitsandbytes", "load_in_8bit": True}


@pytest.mark.parametrize("qc", [BNB_4BIT, BNB_8BIT, {"quant_method": "fp8", "load_in_4bit": True}],
                         ids=["bnb-4bit", "bnb-8bit", "load_in_4bit-wins"])
def test_a_bitsandbytes_checkpoint_is_refused_before_loading(tmp_path, monkeypatch, qc):
    """transformers resolves a `load_in_4bit`/`load_in_8bit` declaration to its bitsandbytes
    quantizer whatever `quant_method` says, so the oracle must too."""
    pytest.importorskip("torch")
    model = declare_quantization(tiny_llama(tmp_path), qc)
    loads = spy_loader(monkeypatch)
    with pytest.raises(OracleError, match="bitsandbytes_[48]bit.*plain modules"):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert loads == [] and not (tmp_path / "oracle").exists()


@pytest.mark.parametrize("qc", [BNB_4BIT, BNB_8BIT, {"quant_method": "fp8", "load_in_8bit": True},
                                {"quant_method": "fp8", "weight_block_size": [128, 128]}, {"quant_method": "mxfp4"},
                                {"quant_method": "eetq"}, {"quant_method": "modelopt", "quant_algo": "NVFP4"},
                                {"quant_method": "bitsandbytes"}])
def test_the_oracle_resolves_a_declaration_to_the_quantizer_transformers_would_use(qc):
    transformers = pytest.importorskip("transformers")
    from transformers.quantizers.auto import AUTO_QUANTIZATION_CONFIG_MAPPING, AutoHfQuantizer, AutoQuantizationConfig
    method = oracle.effective_quant_method(qc)
    if AutoHfQuantizer.supports_quant_method(qc):
        assert type(AutoQuantizationConfig.from_dict(dict(qc))) is AUTO_QUANTIZATION_CONFIG_MAPPING[method]
    else:  # transformers would skip quantization; the oracle refuses
        assert method not in AUTO_QUANTIZATION_CONFIG_MAPPING
        with pytest.raises(OracleError, match="no transformers quantizer"):
            oracle.quantization_plan({"quantization_config": qc}, transformers)


def test_a_quantizer_that_cant_dequantize_is_refused_before_loading(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    model = declare_quantization(tiny_llama(tmp_path), {"quant_method": "eetq", "weights": "int8"})
    loads = spy_loader(monkeypatch)
    with pytest.raises(OracleError, match="eetq"):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert loads == [] and not (tmp_path / "oracle").exists()


def test_a_block_fp8_checkpoint_loads_dequantized_into_plain_modules(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    model = fp8_llama(tmp_path)
    loads = spy_loader(monkeypatch)
    attempts = refuse_network(monkeypatch)
    manifest = run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert attempts == []
    assert loads[0]["kwargs"]["quantization_config"].dequantize is True
    q = loads[0]["model"].model.layers[0].self_attn.q_proj
    assert type(q) is torch.nn.Linear and q.weight.dtype == torch.bfloat16
    assert manifest["quantization"] == {"quant_method": "fp8",
                                        "weights": "dequantized to bfloat16 by transformers' fp8 quantizer"}


def test_the_loader_uses_the_declaration_the_oracle_approved(tmp_path, monkeypatch):
    """config.json is replaced with a bitsandbytes declaration after the plan is made and just
    before the loader runs. The loader gets the approved config, so no quantizer is activated (on
    this host bitsandbytes would fail with ImportError), and the run then publishes nothing because
    the checkpoint changed."""
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    loads = spy_loader(monkeypatch, before=lambda: declare_quantization(model, BNB_4BIT))
    with pytest.raises(OracleError, match="changed during the run"):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert getattr(loads[0]["model"], "hf_quantizer", None) is None
    assert getattr(loads[0]["model"].config, "quantization_config", None) is None
    assert not (tmp_path / "oracle").exists()


@pytest.mark.parametrize("qc", [{"quant_method": "modelopt", "quant_algo": "NVFP4"}, {"quant_method": "some-new-format"}])
def test_a_method_transformers_has_no_quantizer_for_is_refused_before_loading(tmp_path, monkeypatch, qc):
    """transformers would skip quantization and leave the tensors to the model's own weight
    conversion, and nothing checks that the conversion reads every scale."""
    pytest.importorskip("torch")
    model = declare_quantization(tiny_llama(tmp_path), qc)
    loads = spy_loader(monkeypatch)
    with pytest.raises(OracleError, match=f"quant_method {qc['quant_method']} has no transformers quantizer"):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert loads == [] and not (tmp_path / "oracle").exists()


def test_a_modelopt_checkpoint_missing_a_scale_is_refused_before_loading(tmp_path, monkeypatch):
    """The block-FP8 fixture declared `modelopt`, with one projection's scale removed: had it loaded,
    that FP8 weight would have been cast to BF16 unscaled, with nothing left unread to notice."""
    pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file
    model = fp8_llama(tmp_path)
    tensors = load_file(str(model / "model.safetensors"))
    del tensors["model.layers.0.self_attn.q_proj.weight_scale_inv"]
    save_file(tensors, str(model / "model.safetensors"), metadata={"format": "pt"})
    declare_quantization(model, {"quant_method": "modelopt", "quant_algo": "FP8"})
    loads = spy_loader(monkeypatch)
    with pytest.raises(OracleError, match="modelopt"):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert loads == [] and not (tmp_path / "oracle").exists()


def test_quantized_weights_with_no_declaration_are_refused_before_loading(tmp_path, monkeypatch):
    """The block-FP8 fixture with its quantization_config removed: transformers would cast the FP8
    weights to BF16 without their scales."""
    pytest.importorskip("torch")
    model = fp8_llama(tmp_path)
    cfg = json.loads((model / "config.json").read_text())
    del cfg["quantization_config"]
    (model / "config.json").write_text(json.dumps(cfg))
    loads = spy_loader(monkeypatch)
    with pytest.raises(OracleError, match=r"declares no quantization_config.*self_attn\.q_proj\.weight \(F8_E4M3\)"):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert loads == [] and not (tmp_path / "oracle").exists()


def test_a_checkpoint_tensor_nothing_reads_is_refused(tmp_path, monkeypatch):
    """A BF16 checkpoint with a stray scale tensor no module reads: transformers would skip it."""
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file
    model = tiny_llama(tmp_path)
    tensors = load_file(str(model / "model.safetensors"))
    tensors["model.layers.0.self_attn.q_proj.weight_scale_inv"] = torch.ones(1, 1)
    save_file(tensors, str(model / "model.safetensors"), metadata={"format": "pt"})
    loads = spy_loader(monkeypatch)
    with pytest.raises(OracleError, match=r"checkpoint tensors that nothing read: model\.layers\.0\.self_attn\.q_proj\.weight_scale_inv"):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert len(loads) == 1 and not (tmp_path / "oracle").exists()


def test_an_unquantized_checkpoint_records_no_quantization(tmp_path):
    pytest.importorskip("torch")
    manifest = run_oracle(tiny_llama(tmp_path), tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path),
                          max_tokens=16)
    assert manifest["quantization"] is None


def test_a_hub_kernel_request_during_the_load_fails_with_no_network(tmp_path, monkeypatch):
    """A real transformers Hub-kernel fetch (the call MXFP4 makes for its Triton kernels) inside the
    oracle fails without a connection attempt. The same call outside the oracle does reach for the
    Hub, so the guard, not the test machine, is what stops it."""
    pytest.importorskip("torch")
    pytest.importorskip("kernels")
    import huggingface_hub.constants as hub_constants
    from transformers.integrations import hub_kernels
    model = tiny_llama(tmp_path)

    def fetch():
        hub_kernels.get_kernel("kernels-community/gpt-oss-triton-kernels", version=1)
    # The control fetch runs with the Hub online and an empty kernel cache, whatever this test
    # process started with, so only the oracle's guard can explain the difference below.
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    (tmp_path / "control-kernels").mkdir()
    monkeypatch.setenv("KERNELS_CACHE", str(tmp_path / "control-kernels"))
    attempts = refuse_network(monkeypatch)
    with pytest.raises(Exception):
        fetch()
    assert any(host == "huggingface.co" for kind, host in attempts if kind == "getaddrinfo"), attempts
    attempts.clear()
    env = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "USE_HUB_KERNELS", "KERNELS_CACHE")}
    offline = hub_constants.HF_HUB_OFFLINE
    spy_loader(monkeypatch, before=fetch)
    with pytest.raises(OracleError, match="no reference is available"):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert attempts == []
    # The guard is undone afterwards.
    assert {k: os.environ.get(k) for k in env} == env and hub_constants.HF_HUB_OFFLINE == offline


def test_overlapping_guards_in_one_process_never_reopen_the_hub(monkeypatch):
    """Run A is inside the guard; run B asks to enter. B waits until A has restored everything, is
    then offline for its whole run, and the original settings come back after both."""
    import threading
    import huggingface_hub.constants as hub_constants
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    a_inside, a_leave, b_inside = threading.Event(), threading.Event(), threading.Event()
    seen = {}

    def run_a():
        with oracle.hub_closed():
            a_inside.set()
            a_leave.wait(10)

    def run_b():
        a_inside.wait(10)
        with oracle.hub_closed():
            b_inside.set()
            seen["b"] = (hub_constants.HF_HUB_OFFLINE, os.environ["HF_HUB_OFFLINE"], Path(os.environ["KERNELS_CACHE"]).is_dir())
    a, b = threading.Thread(target=run_a), threading.Thread(target=run_b)
    a.start()
    b.start()
    assert a_inside.wait(10)
    assert not b_inside.wait(0.3), "B entered while A was inside"
    a_leave.set()
    a.join(10)
    b.join(10)
    assert seen["b"] == (True, "1", True)
    assert hub_constants.HF_HUB_OFFLINE is False and os.environ["HF_HUB_OFFLINE"] == "0"


def test_a_weight_missing_from_the_checkpoint_is_refused(tmp_path):
    pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file
    model = tiny_llama(tmp_path)
    tensors = load_file(str(model / "model.safetensors"))
    del tensors["model.layers.1.mlp.down_proj.weight"]
    save_file(tensors, str(model / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(OracleError, match="model.layers.1.mlp.down_proj.weight"):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert not (tmp_path / "oracle").exists()


def test_published_bundles_have_explicit_modes_whatever_the_umask(tmp_path):
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    out, judge = tmp_path / "oracle", tmp_path / "judge"
    old = os.umask(0o077)  # what mkdtemp-like defaults would leave: owner-only
    try:
        run_oracle(model, out, judge, held_out_file(tmp_path), max_tokens=16)
    finally:
        os.umask(old)

    def modes(d):
        return {stat.S_IMODE(p.stat().st_mode) for p in [d, *d.rglob("*")] if p.is_dir()}, \
               {stat.S_IMODE(p.stat().st_mode) for p in d.rglob("*") if p.is_file()}
    assert modes(out) == ({0o755}, {0o644})
    assert modes(judge) == ({0o700}, {0o600})


@pytest.mark.parametrize("judge", ["oracle", "oracle/judge", "."])
def test_the_judge_directory_may_not_overlap_the_agent_directory(tmp_path, judge):
    with pytest.raises(OracleError, match="judge-out"):
        check_outputs(tmp_path / "oracle", tmp_path / judge)


def fake_bundle(d: Path, kind: str, run: str, files=("prompts.json",)) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for f in files:
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_text(f"{kind} {run} {f}")
    write_manifest(d, {"format": FORMAT, "set": kind, "run": run})
    return d


def run_id(d: Path) -> str:
    return json.loads((d / "manifest.json").read_text())["run"]


def test_the_oracle_wont_replace_a_directory_that_isnt_a_bundle(tmp_path):
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "notes.txt").write_text("keep me")
    with pytest.raises(OracleError, match="isn't an oracle bundle"):
        check_outputs(tmp_path / "home", tmp_path / "judge")


@pytest.mark.parametrize("manifest", [{"files": {}}, {"format": "other/1", "set": "fixed", "files": {}},
                                      {"format": FORMAT, "set": "held_out", "files": {}}, ["not", "a", "dict"]])
def test_a_directory_with_an_unrelated_manifest_is_refused(tmp_path, manifest):
    d = tmp_path / "oracle"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(OracleError, match="manifest"):
        check_outputs(d, tmp_path / "judge")


def test_a_file_the_manifest_doesnt_list_stops_the_replacement_and_survives(tmp_path):
    out = fake_bundle(tmp_path / "oracle", "fixed", "a")
    (out / "speedbar.json").write_text('{"kind": "vllm"}')
    with pytest.raises(OracleError, match="speedbar.json"):
        check_outputs(out, tmp_path / "judge")
    with pytest.raises(OracleError, match="speedbar.json"):
        commit([(fake_bundle(tmp_path / "new", "fixed", "b"), out, "fixed")])
    assert (out / "speedbar.json").read_text() == '{"kind": "vllm"}' and run_id(out) == "a"


def test_a_rerun_beside_a_saved_speedbar_refuses_and_keeps_it(tmp_path):
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    out, judge, held = tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path)
    run_oracle(model, out, judge, held, max_tokens=16)
    (out / "speedbar.json").write_text("{}")
    before = snapshot(out, judge)
    with pytest.raises(OracleError, match="speedbar.json"):
        run_oracle(model, out, judge, held, max_tokens=8)
    assert snapshot(out, judge) == before and no_staging_left(tmp_path)


def test_both_bundles_are_replaced_together(tmp_path):
    out, judge = fake_bundle(tmp_path / "oracle", "fixed", "a"), fake_bundle(tmp_path / "judge", "held_out", "a")
    new_out = fake_bundle(tmp_path / ".oracle.tmp-1", "fixed", "b")
    new_judge = fake_bundle(tmp_path / ".judge.tmp-1", "held_out", "b")
    commit([(new_judge, judge, "held_out"), (new_out, out, "fixed")])
    assert run_id(out) == run_id(judge) == "b" and no_staging_left(tmp_path)


@pytest.mark.parametrize("fail_on", [".oracle.tmp-", ".judge.tmp-"])
def test_a_failed_publish_restores_both_previous_bundles(tmp_path, monkeypatch, fail_on):
    out, judge = fake_bundle(tmp_path / "oracle", "fixed", "a"), fake_bundle(tmp_path / "judge", "held_out", "a")
    before = snapshot(out, judge)
    new_out = fake_bundle(tmp_path / ".oracle.tmp-1", "fixed", "b")
    new_judge = fake_bundle(tmp_path / ".judge.tmp-1", "held_out", "b")
    real = oracle._move

    def move(src, dst):
        # Fails moving the staged bundle in, after its destination's backup rename has happened.
        if src.name.startswith(fail_on):
            assert not (tmp_path / ("oracle" if "oracle" in fail_on else "judge")).exists()
            raise OSError(5, "Input/output error")
        real(src, dst)
    monkeypatch.setattr(oracle, "_move", move)
    with pytest.raises(OSError, match="Input/output"):
        commit([(new_judge, judge, "held_out"), (new_out, out, "fixed")])
    assert run_id(out) == run_id(judge) == "a" and snapshot(out, judge) == before
    assert not any(p.name.startswith((".oracle.old-", ".judge.old-")) for p in tmp_path.iterdir())


def test_a_failed_retry_leaves_the_last_bundle_intact(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import transformers
    model = tiny_llama(tmp_path)
    out, judge, held = tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path)
    run_oracle(model, out, judge, held, max_tokens=32)
    before = snapshot(out, judge)

    def corrupt_shard(*a, **k):
        raise OSError("model.safetensors: header is corrupt")
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", corrupt_shard)
    with pytest.raises(OracleError, match="couldn't load"):
        run_oracle(model, out, judge, held, max_tokens=16)  # the tokenizer loads; the weights don't
    assert snapshot(out, judge) == before
    assert verify_manifest(out) == [] and verify_manifest(judge) == []
    assert no_staging_left(tmp_path)


def test_a_successful_retry_replaces_the_bundle(tmp_path):
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    out, judge, held = tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path)
    first = run_oracle(model, out, judge, held, max_tokens=32)
    manifest = run_oracle(model, out, judge, held, max_tokens=8)
    assert manifest["max_tokens"] == 8 and verify_manifest(out) == [] and verify_manifest(judge) == []
    assert manifest["run"] != first["run"] and run_id(judge) == manifest["run"]
    assert all(len(ids) <= 8 for ids in json.loads((out / "prompts.json").read_text())["fixed"])


def test_a_nan_in_the_floor_run_publishes_nothing(tmp_path, monkeypatch):
    pytest.importorskip("torch")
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
        run_oracle(model, out, judge, held_out_file(tmp_path), max_tokens=32)
    assert not out.exists() and not judge.exists()
    assert no_staging_left(tmp_path)


@pytest.mark.parametrize("version,ok", [("4.56.0", False), ("5.25.0", False), ("5.25.9", False), ("5.26.0", True),
                                        ("5.27.0.dev0", True), ("6.0.0", True)])
def test_transformers_older_than_qwen4_moe_is_refused(version, ok):
    if ok:
        check_transformers(version)
    else:
        with pytest.raises(OracleError, match="older than the oracle's minimum 5.26"):
            check_transformers(version)


def test_the_declared_transformers_minimum_matches_the_oracle_check():
    import re
    pyproject = (HARNESS / "pyproject.toml").read_text()
    lo = re.search(r'"transformers>=([0-9.]+)"', pyproject).group(1)
    from sparkforge_harness.oracle import MIN_TRANSFORMERS
    assert tuple(int(x) for x in lo.split(".")[:2]) == MIN_TRANSFORMERS


def test_a_fifo_in_a_bundle_stops_the_replacement_and_survives(tmp_path):
    out = fake_bundle(tmp_path / "oracle", "fixed", "a")
    os.mkfifo(out / "progress.fifo")  # a live consumer's pipe: not a regular file, not listed
    with pytest.raises(OracleError, match="progress.fifo"):
        check_outputs(out, tmp_path / "judge")
    with pytest.raises(OracleError, match="progress.fifo"):
        commit([(fake_bundle(tmp_path / "new", "fixed", "b"), out, "fixed")])
    assert stat.S_ISFIFO((out / "progress.fifo").lstat().st_mode) and run_id(out) == "a"


def test_a_symlink_at_a_listed_path_stops_the_replacement(tmp_path):
    out = fake_bundle(tmp_path / "oracle", "fixed", "a")
    (tmp_path / "elsewhere.json").write_text("{}")
    (out / "prompts.json").unlink()
    (out / "prompts.json").symlink_to(tmp_path / "elsewhere.json")
    with pytest.raises(OracleError, match="prompts.json"):
        check_outputs(out, tmp_path / "judge")


class WordTokenizer:
    """Whitespace words to stable ids, with a BOS id first, like a real tokenizer's special token."""
    def __call__(self, text, add_special_tokens=True):
        ids = [int(hashlib.sha256(w.encode()).hexdigest()[:6], 16) for w in text.split()]
        return {"input_ids": ([1] if add_special_tokens else []) + ids}


def test_a_held_out_prompt_that_matches_a_fixed_one_after_cutting_is_refused():
    from sparkforge_harness.prompts import tokenize_sets
    extended = FIXED[0] + " Then the fog lifted and he went to bed."  # a different string ...
    with pytest.raises(PromptError, match="fixed prompt 0"):
        tokenize_sets(WordTokenizer(), 16, [extended])  # ... but the same first 16 ids
    with pytest.raises(PromptError, match="fixed prompt 1"):
        tokenize_sets(WordTokenizer(), 4096, [" ".join(FIXED[1].split()[:5])])  # a prefix of a fixed prompt
    sets = tokenize_sets(WordTokenizer(), 16, TEST_HELD_OUT)
    assert len(sets["held_out"]) == len(TEST_HELD_OUT)


def test_a_held_out_prompt_longer_than_every_fixed_prompt_is_refused():
    # The limits come from the fixed set's noise floor, and an engine's error grows with position.
    from sparkforge_harness.prompts import tokenize_sets
    longest = max(len(t.split()) for t in FIXED) + 1  # WordTokenizer: one id per word, plus BOS
    words = [f"w{i}" for i in range(longest)]
    with pytest.raises(PromptError, match=f"held-out prompt 1 is {longest + 1} tokens, longer than the longest fixed "
                                          f"prompt \\({longest}\\)"):
        tokenize_sets(WordTokenizer(), 4096, ["a short one", " ".join(words)])
    # As long as the longest fixed prompt is fine, and the cut applies before the comparison.
    assert len(tokenize_sets(WordTokenizer(), 4096, [" ".join(words[:-1])])["held_out"][0]) == longest
    assert len(tokenize_sets(WordTokenizer(), 16, [" ".join(words)])["held_out"][0]) == 16


def test_the_oracle_refuses_a_held_out_prompt_that_cuts_to_a_fixed_one(tmp_path):
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    out, judge = tmp_path / "oracle", tmp_path / "judge"
    held = held_out_file(tmp_path, [FIXED[0] + " Then the fog lifted."])
    with pytest.raises(OracleError, match="fixed prompt 0"):
        run_oracle(model, out, judge, held, max_tokens=16)
    assert not out.exists() and not judge.exists() and no_staging_left(tmp_path)


KILL_DURING_COMMIT = r'''
import os, signal, sys
from pathlib import Path
import sparkforge_harness.oracle as oracle
point = sys.argv[1]
judge, out, sj, so = map(Path, sys.argv[2:6])
real_move, real_rmtree = oracle._move, oracle.shutil.rmtree

def move(src, dst):
    if point != "after_moves" and src.name.startswith(point):
        os.kill(os.getpid(), signal.SIGKILL)
    real_move(src, dst)

def rmtree(p, *a, **k):
    if point == "after_moves":
        os.kill(os.getpid(), signal.SIGKILL)
    real_rmtree(p, *a, **k)

oracle._move = move
oracle.shutil.rmtree = rmtree
oracle.commit([(sj, judge, "held_out"), (so, out, "fixed")])
'''


@pytest.mark.parametrize("point,after_kill,recovered", [
    (".judge.tmp-", "judge missing", "a"),   # killed before the new judge bundle went in
    ("oracle", "mixed", "a"),                # new judge bundle in, old fixed bundle not yet moved aside
    (".oracle.tmp-", "fixed missing", "a"),  # killed before the new fixed bundle went in
    ("after_moves", "both new", "b"),        # both in, the old ones not yet deleted
])
def test_a_publication_killed_part_way_is_recovered_to_one_run(tmp_path, point, after_kill, recovered):
    out, judge = fake_bundle(tmp_path / "oracle", "fixed", "a"), fake_bundle(tmp_path / "judge", "held_out", "a")
    old = snapshot(out, judge)
    new_out = fake_bundle(tmp_path / ".oracle.tmp-1", "fixed", "b")
    new_judge = fake_bundle(tmp_path / ".judge.tmp-1", "held_out", "b")
    p = subprocess.run([os.sys.executable, "-c", KILL_DURING_COMMIT, point, str(judge), str(out), str(new_judge),
                        str(new_out)], env={**os.environ, "PYTHONPATH": str(HARNESS / "src")}, capture_output=True)
    assert p.returncode == -9, p.stderr.decode()
    state = {"judge missing": lambda: not judge.exists() and run_id(out) == "a",
             "mixed": lambda: run_id(judge) == "b" and run_id(out) == "a",
             "fixed missing": lambda: run_id(judge) == "b" and not out.exists(),
             "both new": lambda: run_id(judge) == run_id(out) == "b"}[after_kill]
    assert state()
    if after_kill != "both new":
        with pytest.raises(OracleError):
            oracle.check_pair(out, judge)  # a reader refuses the pair until recovery

    oracle.recover([(judge, "held_out"), (out, "fixed")])
    assert oracle.check_pair(out, judge) == recovered
    if recovered == "a":
        assert snapshot(out, judge) == old
    assert not any(q.name.startswith((".oracle.old-", ".judge.old-")) for q in tmp_path.iterdir())
    assert oracle.recover([(judge, "held_out"), (out, "fixed")]) == []  # nothing left to do


def test_recovery_never_touches_a_backup_that_isnt_a_bundle(tmp_path):
    out, judge = fake_bundle(tmp_path / "oracle", "fixed", "a"), fake_bundle(tmp_path / "judge", "held_out", "a")
    stray = tmp_path / ".oracle.old-mine"
    stray.mkdir()
    (stray / "notes.txt").write_text("keep me")
    assert oracle.recover([(judge, "held_out"), (out, "fixed")]) == []
    assert (stray / "notes.txt").read_text() == "keep me"


def test_the_next_oracle_run_recovers_a_killed_publication(tmp_path):
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    out, judge, held = tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path)
    run_oracle(model, out, judge, held, max_tokens=16)
    # The state a kill between the two renames leaves: judge moved aside, nothing put in its place.
    aside = tmp_path / ".judge.old-killed"
    aside.mkdir()
    judge.rename(aside / "bundle")
    manifest = run_oracle(model, out, judge, held, max_tokens=8)
    assert oracle.check_pair(out, judge) == manifest["run"] and no_staging_left(tmp_path)


def test_a_stale_backup_holding_an_added_file_is_kept(tmp_path):
    out, judge = fake_bundle(tmp_path / "oracle", "fixed", "a"), fake_bundle(tmp_path / "judge", "held_out", "a")
    new_out = fake_bundle(tmp_path / ".oracle.tmp-1", "fixed", "b")
    new_judge = fake_bundle(tmp_path / ".judge.tmp-1", "held_out", "b")
    p = subprocess.run([os.sys.executable, "-c", KILL_DURING_COMMIT, "after_moves", str(judge), str(out),
                        str(new_judge), str(new_out)], env={**os.environ, "PYTHONPATH": str(HARNESS / "src")},
                       capture_output=True)
    assert p.returncode == -9, p.stderr.decode()
    (backup,) = [q for q in tmp_path.iterdir() if q.name.startswith(".oracle.old-")]
    (backup / "bundle" / "speedbar.json").write_text('{"kind": "vllm"}')  # saved there by hand afterwards
    did = oracle.recover([(judge, "held_out"), (out, "fixed")])
    assert oracle.check_pair(out, judge) == "b"
    assert (backup / "bundle" / "speedbar.json").read_text() == '{"kind": "vllm"}'
    assert any("kept the stale backup" in line and "speedbar.json" in line for line in did)
    assert not any(q.name.startswith(".judge.old-") for q in tmp_path.iterdir())  # the clean one goes


def test_a_fifo_for_the_manifest_is_refused_without_blocking(tmp_path):
    out = fake_bundle(tmp_path / "oracle", "fixed", "a")
    (out / "manifest.json").unlink()
    os.mkfifo(out / "manifest.json")  # no writer: a plain read would wait forever
    with pytest.raises(OracleError, match="isn't a regular file"):
        check_outputs(out, tmp_path / "judge")
    assert stat.S_ISFIFO((out / "manifest.json").lstat().st_mode)
    assert oracle.bundle_run(out, "fixed") is None


def test_verify_manifest_reports_a_fifo_without_blocking(tmp_path):
    out = fake_bundle(tmp_path / "oracle", "fixed", "a")
    (out / "prompts.json").unlink()
    os.mkfifo(out / "prompts.json")
    assert verify_manifest(out) == ["prompts.json"]


def test_a_checkpoint_that_changes_during_the_run_publishes_nothing(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    out, judge = tmp_path / "oracle", tmp_path / "judge"
    real = oracle.forward_dump
    switched = []

    def switch_after_load(m, ids, path):
        if not switched:  # the model is loaded; now the path's files become another checkpoint's
            cfg = json.loads((model / "config.json").read_text())
            cfg["note"] = "checkpoint B"
            (model / "config.json").write_text(json.dumps(cfg))
            switched.append(True)
        return real(m, ids, path)
    monkeypatch.setattr(oracle, "forward_dump", switch_after_load)
    with pytest.raises(OracleError, match="changed during the run"):
        run_oracle(model, out, judge, held_out_file(tmp_path), max_tokens=16)
    assert not out.exists() and not judge.exists() and no_staging_left(tmp_path)


def test_held_out_references_are_not_kept_in_memory(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import gc
    import weakref
    real = oracle.forward_dump

    class Tensors(dict):  # a dict that can be weakly referenced
        pass
    held_refs = []

    def tracked(model, ids, path):
        gc.collect()
        alive = [n for n, ref in enumerate(held_refs) if ref() is not None]
        assert alive == [], f"held-out references {alive} are still in memory at the next forward pass"
        t = Tensors(real(model, ids, path))
        if "held_out" in path.parts:
            held_refs.append(weakref.ref(t))
        return t
    monkeypatch.setattr(oracle, "forward_dump", tracked)
    model = tiny_llama(tmp_path)
    run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert len(held_refs) == len(TEST_HELD_OUT)


def test_case_aliases_of_one_directory_are_refused_on_a_case_insensitive_volume(tmp_path, monkeypatch):
    monkeypatch.setattr(oracle, "case_insensitive", lambda d: True)
    with pytest.raises(OracleError, match="judge-out"):
        check_outputs(tmp_path / "results" / "Oracle", tmp_path / "results" / "oracle")
    with pytest.raises(OracleError, match="judge-out"):
        check_outputs(tmp_path / "Results" / "oracle", tmp_path / "results" / "oracle" / "judge")
    monkeypatch.setattr(oracle, "case_insensitive", lambda d: False)
    check_outputs(tmp_path / "results" / "Oracle", tmp_path / "results" / "oracle")  # distinct where case matters


def test_case_aliases_are_refused_on_this_hosts_volume_when_it_ignores_case(tmp_path):
    if not oracle.case_insensitive(tmp_path):
        pytest.skip("this volume is case-sensitive")
    with pytest.raises(OracleError, match="judge-out"):
        check_outputs(tmp_path / "results" / "Oracle", tmp_path / "results" / "oracle")


def test_a_backup_that_gains_a_file_during_publication_is_kept(tmp_path, monkeypatch):
    out, judge = fake_bundle(tmp_path / "oracle", "fixed", "a"), fake_bundle(tmp_path / "judge", "held_out", "a")
    new_out = fake_bundle(tmp_path / ".oracle.tmp-1", "fixed", "b")
    new_judge = fake_bundle(tmp_path / ".judge.tmp-1", "held_out", "b")
    real = oracle._move

    def move(src, dst):
        if src == out:  # speedbar renames its result in after commit's check, before the move aside
            (out / "speedbar.json").write_text('{"kind": "vllm"}')
        real(src, dst)
    monkeypatch.setattr(oracle, "_move", move)
    kept = commit([(new_judge, judge, "held_out"), (new_out, out, "fixed")])
    assert oracle.check_pair(out, judge) == "b"
    (backup,) = [q for q in tmp_path.iterdir() if q.name.startswith(".oracle.old-")]
    assert (backup / "bundle" / "speedbar.json").read_text() == '{"kind": "vllm"}'
    assert len(kept) == 1 and "speedbar.json" in kept[0]
    assert not any(q.name.startswith(".judge.old-") for q in tmp_path.iterdir())


def test_staging_left_by_a_killed_run_is_removed_by_the_next(tmp_path):
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    out, judge = tmp_path / "oracle", tmp_path / "judge"
    for leftover in (tmp_path / ".oracle.tmp-killed", tmp_path / ".judge.tmp-killed"):
        (leftover / "reference").mkdir(parents=True)
        (leftover / "reference" / "0.safetensors").write_bytes(b"\0" * 4096)
        (leftover / oracle.STAGING_MARKER).write_text(oracle.STAGING_MARKER_TEXT)  # as stage() leaves it
    run_oracle(model, out, judge, held_out_file(tmp_path), max_tokens=16)
    assert no_staging_left(tmp_path) and oracle.check_pair(out, judge)


def test_a_directory_that_only_shares_the_staging_name_is_left_alone(tmp_path):
    out = tmp_path / "results" / "oracle"
    mine = tmp_path / "results" / ".oracle.tmp-manual"
    mine.mkdir(parents=True)
    (mine / "notes.txt").write_text("keep me")
    with oracle.publication_lock([out]):
        did = oracle.clear_staging([out])
    assert (mine / "notes.txt").read_text() == "keep me"
    assert any("left" in line and "no oracle staging marker" in line for line in did)


def test_published_bundles_carry_no_staging_marker(tmp_path):
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    out, judge = tmp_path / "oracle", tmp_path / "judge"
    run_oracle(model, out, judge, held_out_file(tmp_path), max_tokens=16)
    assert not (out / oracle.STAGING_MARKER).exists() and not (judge / oracle.STAGING_MARKER).exists()
    assert verify_manifest(out) == [] and verify_manifest(judge) == []


def test_a_second_run_publishing_into_the_same_directory_is_refused(tmp_path):
    out, judge = tmp_path / "oracle", tmp_path / "elsewhere" / "judge"
    with oracle.publication_lock([out, judge]):
        p = subprocess.run([os.sys.executable, "-c",
                            "import sys; from pathlib import Path; import sparkforge_harness.oracle as o\n"
                            "try:\n with o.publication_lock([Path(sys.argv[1])]): pass\n"
                            "except o.OracleError as e: print(e); sys.exit(3)", str(out)],
                           env={**os.environ, "PYTHONPATH": str(HARNESS / "src")}, capture_output=True, text=True)
    assert p.returncode == 3 and "another oracle run" in p.stdout
    with oracle.publication_lock([out, judge]):  # released: it can be taken again
        pass


def test_the_last_boundary_is_the_final_blocks_output_not_the_normed_state(tmp_path):
    torch = pytest.importorskip("torch")
    import transformers
    from safetensors.torch import load_file
    model = tiny_llama(tmp_path)
    out = tmp_path / "oracle"
    run_oracle(model, out, tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    t = load_file(str(out / "reference" / "fixed" / "0.safetensors"))
    assert {"hidden.0", "hidden.1", "hidden.2", "final_norm"} <= set(t)  # embeddings, 2 blocks, final norm
    m = transformers.AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16)
    with torch.no_grad():
        normed = m.model.norm(t["hidden.2"])
    assert torch.equal(normed, t["final_norm"])  # final_norm is the norm of the last block's output ...
    assert not torch.equal(t["hidden.2"], t["final_norm"])  # ... and hidden.2 is that output, unnormed


def test_a_backup_that_cant_be_deleted_after_publishing_is_reported_not_raised(tmp_path, monkeypatch):
    out, judge = fake_bundle(tmp_path / "oracle", "fixed", "a"), fake_bundle(tmp_path / "judge", "held_out", "a")
    new_out = fake_bundle(tmp_path / ".oracle.tmp-1", "fixed", "b")
    new_judge = fake_bundle(tmp_path / ".judge.tmp-1", "held_out", "b")
    real = oracle.shutil.rmtree

    def refuse_backups(p, *a, **k):
        if Path(p).name.startswith(".oracle.old-"):
            raise PermissionError(13, "Permission denied", str(p))  # a 0555 directory inside the old bundle
        real(p, *a, **k)
    monkeypatch.setattr(oracle.shutil, "rmtree", refuse_backups)
    kept = commit([(new_judge, judge, "held_out"), (new_out, out, "fixed")])
    assert oracle.check_pair(out, judge) == "b"
    assert len(kept) == 1 and "published, but couldn't remove" in kept[0]


# --- The GPU-idle check (spec "The oracle measures with the GPU otherwise idle") --------------------

def arrive_during_pass(monkeypatch, idle_gpu, proc, passes, fail=None):
    """Wrap `_references` so `proc` appears on the GPU during each pass in `passes` (1-based) and stays
    listed until the watch has seen it once; then it leaves. Timing-independent: the watch's last look
    at the end of the pass always sees it. `fail` is raised from those passes after the work runs."""
    real = oracle._references
    calls, pending = [], {"on": False}

    def listing():
        if pending["on"]:
            pending["on"] = False
            return [proc]
        return list(idle_gpu["procs"])
    monkeypatch.setattr(gpu, "compute_processes", listing)

    def wrapped(*a, **k):
        calls.append(1)
        out = real(*a, **k)
        if len(calls) in passes:
            pending["on"] = True
            if fail is not None:
                raise fail
        return out
    monkeypatch.setattr(oracle, "_references", wrapped)
    return calls


def test_references_another_gpu_process_overlapped_are_computed_again_and_it_is_left_running(tmp_path, monkeypatch,
                                                                                              idle_gpu):
    pytest.importorskip("torch")
    from sparkforge_harness.gpu import GpuProcess
    model = tiny_llama(tmp_path)
    lane = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:  # the lane serves a request during the first pass
        calls = arrive_during_pass(monkeypatch, idle_gpu, GpuProcess(lane.pid, "VLLM::EngineCore", 93808), {1})
        out, judge = tmp_path / "oracle", tmp_path / "judge"
        run_oracle(model, out, judge, held_out_file(tmp_path), max_tokens=32)
        assert len(calls) == 2 and lane.poll() is None
        assert verify_manifest(out) == [] and verify_manifest(judge) == []
    finally:
        lane.kill()
        lane.wait()


def test_a_pass_that_runs_out_of_memory_while_overlapped_is_retried(tmp_path, monkeypatch, idle_gpu):
    torch = pytest.importorskip("torch")
    from sparkforge_harness.gpu import GpuProcess
    model = tiny_llama(tmp_path)
    calls = arrive_during_pass(monkeypatch, idle_gpu, GpuProcess(4244, "VLLM::EngineCore", 93808), {1},
                               fail=torch.cuda.OutOfMemoryError("CUDA out of memory"))
    out, judge = tmp_path / "oracle", tmp_path / "judge"
    run_oracle(model, out, judge, held_out_file(tmp_path), max_tokens=32)
    assert len(calls) == 2 and verify_manifest(out) == [] and verify_manifest(judge) == []


def test_running_out_of_memory_on_an_idle_gpu_is_not_retried(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    calls = []

    def oom(*a, **k):
        calls.append(1)
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")
    monkeypatch.setattr(oracle, "_references", oom)
    with pytest.raises(Exception, match="out of memory"):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=32)
    assert len(calls) == 1 and not (tmp_path / "oracle").exists()


def test_a_process_listed_when_the_pass_starts_spoils_it_before_it_runs(tmp_path, monkeypatch, idle_gpu):
    pytest.importorskip("torch")
    from sparkforge_harness.gpu import GpuProcess
    model = tiny_llama(tmp_path)
    real, calls, looks = oracle._references, [], []
    lane = GpuProcess(4245, "python3", 512)

    def listing():  # idle for the wait, then listed at the watch's first look, then gone
        looks.append(1)
        return [lane] if len(looks) == 2 else []
    monkeypatch.setattr(gpu, "compute_processes", listing)

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)
    monkeypatch.setattr(oracle, "_references", counted)
    run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=32)
    assert len(calls) == 1 and verify_manifest(tmp_path / "oracle") == []


def test_references_overlapped_every_time_publish_nothing(tmp_path, monkeypatch, idle_gpu):
    pytest.importorskip("torch")
    from sparkforge_harness.gpu import GpuProcess
    model = tiny_llama(tmp_path)
    arrive_during_pass(monkeypatch, idle_gpu, GpuProcess(4243, "python3", 512), {1, 2})
    monkeypatch.setattr(oracle, "OVERLAP_RETRIES", 1)
    with pytest.raises(OracleError, match="every one of 2 reference runs was overlapped.*pid 4243"):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=32)
    assert not (tmp_path / "oracle").exists() and not (tmp_path / "judge").exists()


def test_the_oracle_never_starts_while_another_process_holds_the_gpu(tmp_path, monkeypatch, idle_gpu):
    pytest.importorskip("torch")
    from sparkforge_harness.gpu import GpuProcess
    model = tiny_llama(tmp_path)
    monkeypatch.setattr(oracle, "IDLE_TIMEOUT_S", 0)
    idle_gpu["procs"] = [GpuProcess(4242, "VLLM::EngineCore", 93808)]
    loads = spy_loader(monkeypatch)
    with pytest.raises(OracleError, match="pid 4242 \\(VLLM::EngineCore.*nothing was published"):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=32)
    assert loads == [] and not (tmp_path / "oracle").exists()


def test_a_cpu_reference_needs_no_gpu_listing(tmp_path, monkeypatch):
    # On a host without nvidia-smi the GPU listing raises (an idle GPU can't be shown), but a reference
    # computed on the CPU doesn't share the GPU, so the oracle doesn't ask for one.
    pytest.importorskip("torch")
    import sparkforge_harness.gpu as gpu

    def no_nvidia_smi():
        raise gpu.GpuQueryError("nvidia-smi isn't on PATH")
    monkeypatch.setattr(oracle, "_uses_gpu", REAL_USES_GPU)
    monkeypatch.setattr(gpu, "compute_processes", no_nvidia_smi)
    model = tiny_llama(tmp_path)
    run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=32)
    assert (tmp_path / "oracle" / "floor.json").exists()

    class Cuda:
        class cuda:
            @staticmethod
            def is_available():
                return True
    assert REAL_USES_GPU(Cuda, "auto") and not REAL_USES_GPU(Cuda, "cpu")


# --- --timed: references at every timed position, from a sealed speed bar judge directory -----------

def timed_texts(tmp_path: Path, n: int, words: int = 40) -> list[str]:
    """Judge-side timed texts from the tiny Llama's vocabulary, each a different shuffle."""
    import random
    vocab = sorted({w for t in FIXED + TEST_HELD_OUT for w in t.split()})
    return [" ".join(random.Random(i).choices(vocab, k=words)) for i in range(n)]


def sealed_judge(model: Path, tmp_path: Path, name: str = "judge-speedbar", identity: str | None = None,
                 steps: int = 3) -> Path:
    """A speed bar run's judge directory as the speed bar writes it: timed.json for two repeats at
    context 12 (the texts' own tokens), then manifest.json naming it and the agent summary."""
    from transformers import AutoTokenizer
    from sparkforge_harness import timed as timed_mod
    tok = AutoTokenizer.from_pretrained(model)
    plan = timed_mod.plan(tok, timed_texts(tmp_path, 2), [12], 2, steps, [])
    doc = {"format": timed_mod.FORMAT, "checkpoint_identity": identity or checkpoint_identity(model)["sha256"],
           "steps": steps, "source": "held_out_text", "why_source": "test",
           "sequences": [timed_mod.sequence(q["ctx"], q["rep"], q["prefix"], q["own"]) for q in plan]}
    judge = timed_mod.create_dir(tmp_path / name, 0o700)
    (judge / "timed.json").write_text(json.dumps(doc))
    (judge / "vllm-attempt1.log").write_text("a log the run kept\n")
    summary = tmp_path / f"{name}-bar" / "speedbar.json"
    summary.parent.mkdir()
    summary.write_text(json.dumps({"kind": "none"}))
    timed_mod.seal(judge, run=f"run-{name}", kind="none", summary=summary)
    return judge


def test_the_oracle_records_the_reference_at_every_timed_position(tmp_path):
    pytest.importorskip("torch")
    from safetensors.numpy import load_file
    model = tiny_llama(tmp_path)
    timed = sealed_judge(model, tmp_path)
    out, judge = tmp_path / "oracle", tmp_path / "judge"
    manifest = run_oracle(model, out, judge, held_out_file(tmp_path), max_tokens=32, timed=timed)
    doc = json.loads((timed / "timed.json").read_text())
    assert (judge / "timed.json").read_bytes() == (timed / "timed.json").read_bytes()
    jm = json.loads((judge / "manifest.json").read_text())
    assert {"timed.json", "timed/12-1.safetensors", "timed/12-2.safetensors"} <= set(jm["files"])
    assert verify_manifest(judge) == []
    assert manifest["timed"] == {"source": "held_out_text", "steps": 3, "sequences": [[12, 1], [12, 2]],
                                 "sha256": hashlib.sha256((timed / "timed.json").read_bytes()).hexdigest(),
                                 "speedbar_run": "run-judge-speedbar"}
    assert not any("timed" in str(p.relative_to(out)) for p in out.rglob("*"))  # judge-only
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, attn_implementation="sdpa")
    for q in doc["sequences"]:
        r = load_file(str(judge / "timed" / f"{q['ctx']}-{q['rep']}.safetensors"))
        # Row i answers position ctx-1+i: first the prefill's last position, then each timed step.
        assert r["positions"].tolist() == list(range(q["ctx"] - 1, q["ctx"] + 3))
        # The tokens the judge forces are exactly the ones the timed steps consumed, then the last.
        assert r["token"].tolist() == q["consumed"] + [q["last"]]
        assert (r["logprob"] <= r["top1_logprob"] + 1e-6).all() and (r["top1_logprob"] <= 0).all()
        # The same rows from a plain teacher-forced pass over the whole sequence.
        with torch.no_grad():
            lp = torch.log_softmax(m(torch.tensor([q["prefix"] + q["consumed"]])).logits[0, -4:].float(), -1)
        assert r["top1"].tolist() == lp.argmax(-1).tolist()
        assert r["logprob"] == pytest.approx(lp[range(4), r["token"].tolist()].numpy(), abs=1e-4)


def test_timed_sequences_for_another_checkpoint_are_refused(tmp_path):
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    timed = sealed_judge(model, tmp_path, identity="0" * 64)
    with pytest.raises(OracleError, match="not this checkpoint"):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=32, timed=timed)
    assert not (tmp_path / "oracle").exists()


def test_timed_sequences_inside_the_agent_readable_output_are_refused(tmp_path):
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    out = tmp_path / "oracle"
    out.mkdir()
    timed = sealed_judge(model, out)
    with pytest.raises(OracleError, match="inside --out"):
        run_oracle(model, out, tmp_path / "judge", held_out_file(tmp_path), max_tokens=32, timed=timed)


@pytest.mark.parametrize("damage", ["unsealed", "timed_changed", "log_changed", "summary_changed", "failed_run",
                                    "listed_outside"])
def test_a_judge_directory_that_isnt_one_finished_run_is_refused_before_loading(tmp_path, monkeypatch, damage):
    pytest.importorskip("torch")
    model = tiny_llama(tmp_path)
    timed = sealed_judge(model, tmp_path)
    m = json.loads((timed / "manifest.json").read_text())
    if damage == "unsealed":  # the run was stopped before its last write
        (timed / "manifest.json").unlink()
        match = "didn't finish"
    elif damage == "timed_changed":
        doc = json.loads((timed / "timed.json").read_text())
        doc["sequences"][0]["last"] = 1 - doc["sequences"][0]["last"] if doc["sequences"][0]["last"] < 2 else 0
        (timed / "timed.json").write_text(json.dumps(doc))
        match = "timed.json doesn't match"
    elif damage == "log_changed":
        (timed / "vllm-attempt1.log").write_text("edited\n")
        match = "vllm-attempt1.log doesn't match"
    elif damage == "summary_changed":  # another run's summary at the same path
        Path(m["summary"]["path"]).write_text(json.dumps({"kind": "vllm"}))
        match = "isn't the one this run wrote"
    elif damage == "failed_run":
        del m["files"]["timed.json"]
        (timed / "timed.json").unlink()
        m["kind"] = "failed"
        (timed / "manifest.json").write_text(json.dumps(m))
        match = "decided no timed tokens"
    else:
        m["files"]["../escape"] = "0" * 64
        (timed / "manifest.json").write_text(json.dumps(m))
        match = "isn't a file inside"
    loads = spy_loader(monkeypatch)
    with pytest.raises(OracleError, match=match):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=32, timed=timed)
    assert loads == [] and not (tmp_path / "oracle").exists()


@pytest.mark.parametrize("like,match", [("fixed", "shares its first 16 tokens with fixed prompt 0"),
                                        ("fixed_two", "shares its first 2 tokens with fixed prompt 0"),
                                        ("held_out", "shares its first 8 tokens with held-out correctness prompt 0"),
                                        ("warm_up", "shares its first 1 tokens with fixed prompt 0 after its first token")])
def test_a_timed_prefix_that_opens_like_a_prompt_of_the_bundle_is_refused(tmp_path, like, match):
    """Agents can read the fixed prompts, and an engine is run on the held-out ones before it is timed:
    a timed prefix may share its BOS with either and no more."""
    pytest.importorskip("torch")
    from transformers import AutoTokenizer
    from sparkforge_harness import timed as timed_mod
    model = tiny_llama(tmp_path)
    tok = AutoTokenizer.from_pretrained(model)
    fixed0 = tok(FIXED[0], add_special_tokens=True)["input_ids"]
    held0 = tok(TEST_HELD_OUT[0], add_special_tokens=True)["input_ids"]
    other = tok(timed_texts(tmp_path, 1)[0], add_special_tokens=False)["input_ids"]
    assert len(fixed0) >= 20 and len(held0) >= 11 and fixed0[1] != held0[1] and other[0] not in (fixed0[2], held0[1])
    seq = {"fixed": timed_mod.sequence(16, 1, fixed0[:16], fixed0[16:19]),
           "fixed_two": timed_mod.sequence(16, 1, fixed0[:2] + other[:14], other[14:17]),
           "held_out": timed_mod.sequence(8, 1, held0[:8], held0[8:11]),
           # Starts with a fixed prompt's second token: the first token of a warm-up the judge may send.
           "warm_up": timed_mod.sequence(16, 1, [fixed0[1]] + other[:15], other[15:18])}[like]
    doc = {"format": timed_mod.FORMAT, "checkpoint_identity": checkpoint_identity(model)["sha256"], "steps": 2,
           "source": "held_out_text", "why_source": "test", "sequences": [seq]}
    judge = timed_mod.create_dir(tmp_path / "judge-speedbar", 0o700)
    (judge / "timed.json").write_text(json.dumps(doc))
    timed_mod.seal(judge, run="r", kind="none", summary=None)
    with pytest.raises(OracleError, match=match):
        run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=32, timed=judge)
    assert not (tmp_path / "oracle").exists() and not (tmp_path / "judge").exists()


def test_a_tiktoken_vocabulary_loads_without_the_checkpoints_code_or_tiktokens_cache(tmp_path, monkeypatch):
    """Qwen4 ships its vocabulary only as `tiktoken.model`, with `auto_map` pointing at its own
    tokenizer code. The oracle's tokenizer is transformers' conversion of that file: the checkpoint's
    code never runs, and a copy tiktoken cached earlier for the same path is not used."""
    pytest.importorskip("transformers")
    import base64
    import hashlib
    from qwen4_fixture import tiktoken_tokenizer
    ckpt = tiktoken_tokenizer(tmp_path / "ckpt")
    # A stale cache entry for this path, as an earlier checkpoint at the same path would have left:
    # without "abc" and "ab", so "ab abc" would split into bytes.
    cache = tmp_path / "tiktoken-cache"
    cache.mkdir()
    stale = "".join(f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256))
    for key in {str(ckpt / "tiktoken.model"), str((ckpt / "tiktoken.model").resolve())}:
        (cache / hashlib.sha1(key.encode()).hexdigest()).write_text(stale)
    before = sorted(p.name for p in cache.iterdir())
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache))
    with oracle.hub_closed():
        tok = oracle.load_tokenizer(ckpt)
    assert tok("ab abc").input_ids == [256, 32, 257]
    assert tok.eos_token_id == 260
    assert sorted(p.name for p in cache.iterdir()) == before, "tiktoken wrote to its cache"
    assert os.environ["TIKTOKEN_CACHE_DIR"] == str(cache)


def test_the_model_loads_one_tensor_at_a_time(tmp_path, monkeypatch):
    """transformers materializes checkpoint tensors through `spawn_materialize`; with a thread pool it
    reads tensors ahead of the parameters being built, which raised the peak memory of a Qwen4 load on
    spark-5. The oracle's load passes no thread pool, and the setting is undone afterwards."""
    pytest.importorskip("torch")
    import transformers.core_model_loading as loading
    real, pools = loading.spawn_materialize, []

    def spy(thread_pool, *a, **k):
        pools.append(thread_pool)
        return real(thread_pool, *a, **k)
    monkeypatch.setattr(loading, "spawn_materialize", spy)
    monkeypatch.delenv("HF_DEACTIVATE_ASYNC_LOAD", raising=False)
    model = tiny_llama(tmp_path)
    run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert pools and all(p is None for p in pools), f"{sum(p is not None for p in pools)} of {len(pools)} via a pool"
    assert "HF_DEACTIVATE_ASYNC_LOAD" not in os.environ


def test_the_checkpoint_is_read_with_pread_not_mmap(tmp_path, monkeypatch):
    """transformers opens each shard through `modeling_utils.safe_open`, by default as a private
    mapping kept open for the whole load, which on a GB10 held Qwen4's checkpoint twice. Every shard
    the oracle's load opens uses the `pread` backend, and transformers' own function is back after."""
    pytest.importorskip("torch")
    import transformers.modeling_utils as mu
    real, backends = mu.safe_open, []

    def spy(*a, **k):
        backends.append(k.get("backend"))
        return real(*a, **k)
    monkeypatch.setattr(mu, "safe_open", spy)
    model = tiny_llama(tmp_path)
    run_oracle(model, tmp_path / "oracle", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert backends and set(backends) == {"pread"}, backends
    assert mu.safe_open is spy


# A 6-layer Inkling 2 Loop whose layers 2 and 3 run three times per token: 10 decoder-layer calls, so
# 11 layer boundaries, the embeddings included. It loads only through the conditional-generation
# class (a vision tower and a text model) and has no SDPA attention, like Inkling 2 Mini.
INKLING_CALLS = 2 + 2 * 3 + 2


def tiny_inkling(tmp_path: Path, dtype="bfloat16") -> Path:
    transformers = pytest.importorskip("transformers")
    import torch
    fast, vocab = word_tokenizer()
    n = len(vocab)
    text = dict(vocab_size=n + n % 2, unpadded_vocab_size=n, hidden_size=64, num_hidden_layers=6, num_attention_heads=2,
                num_key_value_heads=1, head_dim=32, swa_num_attention_heads=2, swa_num_key_value_heads=1, swa_head_dim=32,
                sliding_window_size=8, d_rel=4, rel_extent=16, layer_types=["hybrid_sliding", "hybrid"] * 3,
                moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=2, n_layers_per_attn_res_block=2,
                loop_layer_index_start=2, loop_layer_index_end=4, loop_num_passes=3, loop_gate_rank=8, eos_token_id=1)
    vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                  projection_hidden_dim=64, text_hidden_size=64, posemb_grid_size=4)
    torch.manual_seed(0)
    cfg = transformers.Inkling2LoopConfig(text_config=text, vision_config=vision, image_token_id=n - 1)
    model = transformers.Inkling2LoopForConditionalGeneration(cfg)
    for name, p in model.named_parameters():  # random residual queries, so no attention residual is a plain mean
        if name.endswith("query"):
            torch.nn.init.normal_(p, std=0.5)
    out = tmp_path / "tiny-inkling"
    model.to(getattr(torch, dtype)).save_pretrained(out, safe_serialization=True)
    fast.save_pretrained(out)
    return out


def test_an_inkling_checkpoint_records_a_boundary_per_layer_call_and_an_eager_floor(tmp_path):
    """Inkling 2 Mini loads only through its conditional-generation class, runs layers 6 to 17 three
    times, and has no SDPA attention. The reference is eager attention computed in float32, with a
    boundary per decoder-layer call, and the floor is that against plain eager."""
    torch = pytest.importorskip("torch")
    import transformers
    from safetensors.torch import load_file
    model_dir = tiny_inkling(tmp_path)
    out, judge = tmp_path / "oracle", tmp_path / "judge"
    manifest = run_oracle(model_dir, out, judge, held_out_file(tmp_path), max_tokens=32)
    assert manifest["model_type"] == "inkling2_loop"
    floor = json.loads((out / "floor.json").read_text())
    assert floor["runs"] == [oracle.FP32_EAGER, "eager"]
    assert len(floor["per_layer_rel_rms"]) == INKLING_CALLS + 1 and max(floor["per_layer_rel_rms"]) > 0
    ref = load_file(str(out / "reference" / "fixed" / "0.safetensors"))
    assert sorted(k for k in ref if k.startswith("hidden.")) == sorted(f"hidden.{i}" for i in range(INKLING_CALLS + 1))
    # Each boundary after the embeddings is the output of that decoder-layer call, in call order.
    m = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="eager").eval()
    oracle.set_attention(m, oracle.FP32_EAGER)
    calls = []
    for layer in m.get_decoder().layers:
        layer.register_forward_hook(lambda mod, args, output: calls.append(output))
    with torch.no_grad():
        m(input_ids=ref["input_ids"][None], use_cache=False)
    assert len(calls) == INKLING_CALLS
    for i, c in enumerate(calls, start=1):
        assert torch.equal(ref[f"hidden.{i}"], c[0]), f"hidden.{i}"


def test_the_float32_eager_attention_is_eager_up_to_rounding(tmp_path):
    """On float32 inputs the reference's float32 eager attention computes exactly what eager does;
    on bf16 inputs it differs, so the floor against eager is nonzero."""
    torch = pytest.importorskip("torch")
    import transformers
    ids = torch.tensor([[3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25]])
    for dtype, same in (("float32", True), ("bfloat16", False)):
        m = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(
            tiny_inkling(tmp_path / dtype, dtype), dtype=getattr(torch, dtype), attn_implementation="eager").eval()
        runs = oracle.attention_runs(False)
        assert runs == (oracle.FP32_EAGER, "eager")
        logits = []
        for impl in runs:
            oracle.set_attention(m, impl)
            with torch.no_grad():
                logits.append(m(input_ids=ids, use_cache=False).logits)
        assert torch.equal(*logits) == same, dtype
