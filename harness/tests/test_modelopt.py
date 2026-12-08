"""The oracle on ModelOpt checkpoints: Qwen4 MoE (NVFP4 experts, MXFP8 projections, an FP8 n-gram
table) loads with every scale read, to exactly the values of its BF16-dequantized copy, and a
checkpoint missing any scale is refused before anything loads (spec `model-onboarding`, "Quantized
checkpoints load through plain modules")."""
import json
import math
import re
from pathlib import Path

import pytest

import sparkforge_harness.modelopt as modelopt
import sparkforge_harness.oracle as oracle
from sparkforge_harness.oracle import OracleError
from sparkforge_harness.prompts import FIXED
from qwen4_fixture import e2m1_value, modelopt_qwen4, rewrite, to_bf16
from test_oracle import TEST_HELD_OUT, held_out_file, no_staging_left, run_oracle

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

WORDS = [w for t in FIXED + TEST_HELD_OUT for w in t.split()]
L = "model.language_model.layers"


@pytest.fixture
def qwen4(tmp_path):
    return modelopt_qwen4(tmp_path, WORDS)


def model_loads(monkeypatch) -> list:
    """Every model the run builds through transformers (any class), with its loading info."""
    real = transformers.PreTrainedModel.from_pretrained.__func__
    loads = []

    def spy(cls, *a, **k):
        got = real(cls, *a, **k)
        loads.append(got[0] if isinstance(got, tuple) else got)
        return got
    monkeypatch.setattr(transformers.PreTrainedModel, "from_pretrained", classmethod(spy))
    return loads


def references(d: Path) -> dict:
    from safetensors.torch import load_file
    return {str(p.relative_to(d)): load_file(str(p)) for p in sorted(d.rglob("*.safetensors"))}


def test_a_qwen4_modelopt_checkpoint_gives_exactly_the_reference_of_its_dequantized_copy(qwen4, tmp_path, monkeypatch):
    quant, plain = qwen4
    loads = model_loads(monkeypatch)
    held = held_out_file(tmp_path)
    m = run_oracle(quant, tmp_path / "q-out", tmp_path / "q-judge", held, max_tokens=16)
    p = run_oracle(plain, tmp_path / "p-out", tmp_path / "p-judge", held, max_tokens=16)
    q_model, p_model = loads

    # Every weight transformers loaded equals the expected dequantized value, bit for bit.
    q_state, p_state = q_model.state_dict(), p_model.state_dict()
    ngram = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    assert set(q_state) == set(p_state) - {ngram}  # the FP8 table isn't a loaded weight
    assert [k for k in q_state if not torch.equal(q_state[k], p_state[k])] == []
    table = q_model.model.layers[1].ple.ple_embedding.ngram_embedding
    assert type(table).__name__ == "Fp8Table" and table.table.dtype == torch.float8_e4m3fn
    assert torch.equal(modelopt.dequantize_fp8(table.table, table.scale), p_state[ngram])

    # And so does every reference, floor and held-out file the two runs published.
    for out_q, out_p in (("q-out", "p-out"), ("q-judge", "p-judge")):
        rq, rp = references(tmp_path / out_q), references(tmp_path / out_p)
        assert rq.keys() == rp.keys() and rq
        for f in rq:
            assert rq[f].keys() == rp[f].keys()
            assert [k for k in rq[f] if not torch.equal(rq[f][k], rp[f][k])] == [], f
    assert (tmp_path / "q-out" / "floor.json").read_text() == (tmp_path / "p-out" / "floor.json").read_text()

    q = m["quantization"]
    assert q["quant_method"] == "modelopt" and "dequantized to bfloat16" in q["weights"]
    assert q["layers"] == {"NVFP4": 4 * 8 * 3, "MXFP8": 3 * 3 + 4, "FP8 tables": 1}
    assert q["scales_not_applied"]["counts"] == {"input": 96, "k_cache": 1, "v_cache": 1}
    assert q["tables"][f"{L}.1.ple.ple_embedding.ngram_embedding"]["shards"] == 4
    assert p["quantization"] is None
    assert no_staging_left(tmp_path)  # the dequantized copy is gone


def test_hidden_states_are_the_hyper_connection_streams_and_final_norm_the_mixed_state(qwen4, tmp_path):
    """Qwen4 carries hc_count residual streams: each boundary records all of them (4 x hidden), the
    embeddings repeated for boundary 0, and `final_norm` is the hyper-connection mixer's output, the
    input to lm_head (Qwen4 has no final RMSNorm)."""
    quant, _ = qwen4
    run_oracle(quant, tmp_path / "out", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    r = references(tmp_path / "out")["reference/fixed/0.safetensors"]
    n = r["input_ids"].shape[0]
    assert sorted(k for k in r if k.startswith("hidden.")) == [f"hidden.{i}" for i in range(5)]
    assert all(r[f"hidden.{i}"].shape == (n, 4 * 64) for i in range(5))
    assert r["final_norm"].shape == (n, 64)
    h0 = r["hidden.0"].reshape(n, 4, 64)
    assert all(torch.equal(h0[:, 0], h0[:, s]) for s in range(1, 4))


@pytest.mark.parametrize("tensor", [
    f"{L}.2.mlp.experts.5.up_proj.weight_scale",
    f"{L}.0.mlp.experts.0.gate_proj.weight_scale_2",
    f"{L}.3.mlp.experts.7.down_proj.input_scale",
    f"{L}.0.linear_attn.out_proj.weight_scale",
    f"{L}.3.self_attn.q_proj.weight_scale",
    f"{L}.3.self_attn.k_proj.k_scale",
    f"{L}.1.ple.ple_embedding.ngram_embedding.weight_scale",
    f"{L}.1.ple.ple_embedding.ngram_embedding.shard_2.weight",
    f"{L}.1.mlp.experts.3.down_proj.weight",
], ids=["nvfp4-block", "nvfp4-global", "nvfp4-input", "mxfp8-gdn", "mxfp8-attn", "kv-cache", "fp8-table-scale",
        "fp8-table-shard", "nvfp4-weight"])
def test_a_missing_quantized_tensor_is_refused_before_loading_naming_it(qwen4, tmp_path, monkeypatch, tensor):
    quant, _ = qwen4
    rewrite(quant, lambda ts: ts.pop(tensor))
    loads = model_loads(monkeypatch)
    with pytest.raises(OracleError, match=rf"refused before loading: .* \({tensor.replace('.', r'\.')}\)"):
        run_oracle(quant, tmp_path / "out", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert loads == [] and not (tmp_path / "out").exists() and no_staging_left(tmp_path)


def test_a_quantized_tensor_outside_the_declared_layers_is_refused(qwen4, tmp_path, monkeypatch):
    quant, _ = qwen4
    name = f"{L}.0.mlp.shared_expert.down_proj.weight"
    rewrite(quant, lambda ts: ts.update({name: ts[name].to(torch.float8_e4m3fn)}))
    loads = model_loads(monkeypatch)
    with pytest.raises(OracleError, match=rf"outside quantization_config\.quantized_layers.*{name}"):
        run_oracle(quant, tmp_path / "out", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert loads == []


def test_a_stray_scale_is_refused(qwen4, tmp_path, monkeypatch):
    """A BF16 layer with a scale beside it: something meant that scale for this weight."""
    quant, _ = qwen4
    name = f"{L}.0.mlp.shared_expert.down_proj.weight_scale"
    rewrite(quant, lambda ts: ts.update({name: torch.ones(1)}))
    loads = model_loads(monkeypatch)
    with pytest.raises(OracleError, match=rf"scale tensors outside .*{name}"):
        run_oracle(quant, tmp_path / "out", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert loads == []


def test_a_scale_of_the_wrong_shape_is_refused(qwen4, tmp_path):
    quant, _ = qwen4
    name = f"{L}.0.mlp.experts.1.gate_proj.weight_scale"
    rewrite(quant, lambda ts: ts.update({name: ts[name][:, :2].contiguous()}))
    with pytest.raises(OracleError, match=rf"{name} .*has shape \[32, 2\], not \[32, 4\]"):
        run_oracle(quant, tmp_path / "out", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)


def test_kv_cache_scales_without_a_declared_kv_cache_scheme_are_refused(qwen4, tmp_path):
    quant, _ = qwen4
    cfg = json.loads((quant / "config.json").read_text())
    del cfg["quantization_config"]["kv_cache_scheme"]
    (quant / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(OracleError, match=r"scale tensors outside .*self_attn\.k_proj\.k_scale"):
        run_oracle(quant, tmp_path / "out", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)


def test_an_undeclared_quantized_layer_list_is_refused(qwen4, tmp_path):
    quant, _ = qwen4
    cfg = json.loads((quant / "config.json").read_text())
    del cfg["quantization_config"]["quantized_layers"]
    (quant / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(OracleError, match="no quantized_layers"):
        run_oracle(quant, tmp_path / "out", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)


def test_modelopt_for_an_architecture_with_no_layout_check_is_refused():
    """Inkling 2 Mini stays refused until SHA-1023 adds its own layout check."""
    with pytest.raises(OracleError, match=r"modelopt has no transformers quantizer.*only for qwen4_moe.*'inkling2_loop'"):
        oracle.quantization_plan({"model_type": "inkling2_loop", "quantization_config": {"quant_method": "modelopt"}},
                                 transformers)


def test_too_little_disk_for_the_dequantized_copy_publishes_nothing(qwen4, tmp_path, monkeypatch):
    quant, _ = qwen4
    import shutil
    from collections import namedtuple
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(1 << 40, 1 << 40, 1 << 20))
    loads = model_loads(monkeypatch)
    with pytest.raises(OracleError, match=r"dequantized copy needs about .* GB free"):
        run_oracle(quant, tmp_path / "out", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert loads == [] and not (tmp_path / "out").exists() and no_staging_left(tmp_path)


def refused_before_loading(quant, tmp_path, monkeypatch, pattern):
    loads = model_loads(monkeypatch)
    with pytest.raises(OracleError, match=rf"refused before loading: .*{pattern}"):
        run_oracle(quant, tmp_path / "out", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert loads == [] and not (tmp_path / "out").exists() and no_staging_left(tmp_path)


TABLE = f"{L}.1.ple.ple_embedding.ngram_embedding"


@pytest.mark.parametrize("other,why", [
    ("zzz.layers.1.ple.ple_embedding.ngram_embedding", "isn't at model\\.language_model\\.layers\\.<i>"),
    (f"{L}.01.ple.ple_embedding.ngram_embedding", "isn't at model\\.language_model\\.layers\\.<i>"),
    (f"{L}.0.ple.ple_embedding.ngram_embedding", "is on layer 0, which has no n-gram embedding"),
], ids=["other-prefix", "leading-zero", "no-ple-layer"])
def test_a_second_fp8_table_declaration_is_refused_before_it_can_stand_in_for_the_real_one(
        qwen4, tmp_path, monkeypatch, other, why):
    """A complete, same-shaped FP8 table with different values, declared beside the real one."""
    quant, _ = qwen4

    def add(ts):
        for i in range(4):
            ts[f"{other}.shard_{i}.weight"] = (ts[f"{TABLE}.shard_{i}.weight"].float() * -1).to(torch.float8_e4m3fn)
        ts[f"{other}.weight_scale"] = ts[f"{TABLE}.weight_scale"].clone()
    rewrite(quant, add)
    cfg = json.loads((quant / "config.json").read_text())
    cfg["quantization_config"]["quantized_layers"][other] = {"quant_algo": "FP8"}
    (quant / "config.json").write_text(json.dumps(cfg))
    refused_before_loading(quant, tmp_path, monkeypatch, rf"FP8 table {re.escape(other)} {why}")


def own_shard(quant: Path, name: str) -> Path:
    """Moves one tensor into a safetensors file of its own, keeping the index in step."""
    from safetensors.torch import load_file, save_file
    index = json.loads((quant / modelopt.INDEX).read_text())
    src = quant / index["weight_map"][name]
    ts = load_file(str(src))
    t = ts.pop(name)
    save_file(ts, str(src), metadata={"format": "pt"})
    dest = quant / "model-extra.safetensors"
    save_file({name: t}, str(dest), metadata={"format": "pt"})
    index["weight_map"][name] = dest.name
    (quant / modelopt.INDEX).write_text(json.dumps(index))
    return dest


def test_a_shard_truncated_after_its_header_is_refused_naming_the_tensor(qwen4, tmp_path, monkeypatch):
    """An input scale is never opened by the conversion (it isn't applied), so only the header check
    can notice that its data is gone."""
    quant, _ = qwen4
    name = f"{L}.0.mlp.experts.0.gate_proj.input_scale"
    f = own_shard(quant, name)
    raw = f.read_bytes()
    f.write_bytes(raw[:8 + int.from_bytes(raw[:8], "little")])
    refused_before_loading(quant, tmp_path, monkeypatch, rf"{re.escape(name)}'s data .* runs past .*truncated")


def test_an_oversized_header_length_is_refused_without_reading_the_payload(qwen4, tmp_path, monkeypatch):
    quant, _ = qwen4
    f = quant / "model-00001-of-00002.safetensors"
    raw = bytearray(f.read_bytes())
    raw[:8] = (5 * 10 ** 9).to_bytes(8, "little")
    f.write_bytes(bytes(raw))
    # Refused on the declared length alone: reading it would have pulled the payload in first.
    refused_before_loading(quant, tmp_path, monkeypatch, rf"{f.name} declares a header of 5000000000 bytes")


def test_an_unindexed_backup_cannot_supply_a_scale_missing_from_its_indexed_shard(qwen4, tmp_path, monkeypatch):
    """The index still puts the scale in its shard; an older copy sits in a file the index doesn't name."""
    from safetensors.torch import load_file, save_file
    quant, _ = qwen4
    name = f"{L}.0.linear_attn.out_proj.weight_scale"
    shard = json.loads((quant / modelopt.INDEX).read_text())["weight_map"][name]
    ts = load_file(str(quant / shard))
    stale = ts.pop(name) - 1
    save_file(ts, str(quant / shard), metadata={"format": "pt"})
    save_file({name: stale}, str(quant / "backup.safetensors"), metadata={"format": "pt"})
    refused_before_loading(quant, tmp_path, monkeypatch,
                           rf"puts tensors in files that don't hold them: {re.escape(name)} \({shard}\)")


def test_a_tensor_the_index_does_not_list_is_refused(qwen4, tmp_path, monkeypatch):
    quant, _ = qwen4
    name = f"{L}.3.self_attn.k_proj.k_scale"
    index = json.loads((quant / modelopt.INDEX).read_text())
    del index["weight_map"][name]
    (quant / modelopt.INDEX).write_text(json.dumps(index))
    refused_before_loading(quant, tmp_path, monkeypatch, rf"{re.escape(name)} is stored in .*doesn't list it")


def test_a_failed_deletion_of_the_dequantized_copy_is_retried_by_the_cleanup(qwen4, tmp_path, monkeypatch):
    import shutil
    quant, _ = qwen4
    real, failed = shutil.rmtree, []

    def flaky(path, *a, **k):  # the dequantized copy is the staging directory holding an index
        if not failed and (Path(path) / modelopt.INDEX).exists():
            failed.append(Path(path))
            raise OSError("injected: the deletion failed")
        return real(path, *a, **k)
    monkeypatch.setattr(oracle.shutil, "rmtree", flaky)
    with pytest.raises(OSError, match="injected"):
        run_oracle(quant, tmp_path / "out", tmp_path / "judge", held_out_file(tmp_path), max_tokens=16)
    assert failed and not failed[0].exists() and no_staging_left(tmp_path)


# --- the dequantizers against values computed in float64 from the format definitions ---------------

def test_nvfp4_decodes_every_code_and_scales_once():
    codes = torch.arange(16, dtype=torch.uint8).repeat(3, 2)              # [3, 32]: every code, twice per row
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)                        # first value in the low nibble
    block = torch.tensor([[0.75, 448.0], [2.0 ** -9, 1.5], [3.0, 0.5]]).to(torch.float8_e4m3fn)
    g = torch.tensor(1 / 3, dtype=torch.float32)                           # not a power of two: one rounding
    lut = torch.tensor([e2m1_value(c) for c in range(16)], dtype=torch.float64)
    want = to_bf16(lut[codes.long()] * block.double().repeat_interleave(16, 1) * g.double())
    assert torch.equal(modelopt.dequantize_nvfp4(packed, block, g), want)


def test_mxfp8_scales_by_a_power_of_two_and_refuses_nan():
    w = (torch.randn(2, 64, generator=torch.Generator().manual_seed(0)) * 100).to(torch.float8_e4m3fn)
    e = torch.tensor([[0, 127], [140, 254]], dtype=torch.uint8)
    want = to_bf16(w.double() * torch.pow(2.0, e.double() - 127).repeat_interleave(32, 1))
    assert torch.equal(modelopt.dequantize_mxfp8(w, e), want)
    with pytest.raises(modelopt.ModelOptError, match="NaN"):
        modelopt.dequantize_mxfp8(w, torch.tensor([[255, 127], [127, 127]], dtype=torch.uint8))


def test_an_fp8_table_lookup_equals_the_dequantized_bf16_table_bit_for_bit():
    g = torch.Generator().manual_seed(3)
    values = (torch.randn(50, 16, generator=g) * 3).to(torch.float8_e4m3fn)
    scale = torch.tensor([0.0703125], dtype=torch.bfloat16)
    table = modelopt._table_class()(50, 16)
    table.install(values, scale)
    emb = torch.nn.Embedding(50, 16).to(torch.bfloat16)
    emb.weight.data = modelopt.dequantize_fp8(values, scale)
    ids = torch.randint(0, 50, (2, 7, 4), generator=g)
    assert torch.equal(table(ids), emb(ids)) and table(ids).dtype == torch.bfloat16
    assert list(dict(table.named_parameters())) == [] and table.state_dict() == {}


def test_the_two_quantized_dtype_lists_agree():
    assert modelopt.QUANTIZED_STORAGE == oracle.QUANTIZED_STORAGE


def test_the_dequantized_copy_size_estimate_is_close(qwen4, tmp_path):
    quant, _ = qwen4
    cfg = json.loads((quant / "config.json").read_text())
    layout = modelopt.check_layout(quant, cfg)
    dest = tmp_path / "copy"
    dest.mkdir()
    modelopt.dequantize_checkpoint(quant, layout, dest, cfg)
    written = sum(f.stat().st_size for f in dest.glob("*.safetensors"))
    assert math.isclose(written, modelopt.output_bytes(layout), rel_tol=0.05)
    assert "quantization_config" not in json.loads((dest / "config.json").read_text())
    oracle.check_unquantized_storage(dest)
