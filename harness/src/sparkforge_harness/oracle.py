"""The oracle: before any agent starts, load the checkpoint in HF transformers and record, teacher
forced on the fixed and held-out prompt sets, the hidden state at every layer boundary and the final
logits, with a checksum manifest; then measure the reference's noise floor (spec
`model-onboarding`). Agents can read the output but never change it.

Output directory:
    prompts.json                   token ids per set (what every engine is fed)
    reference/<set>/<n>.safetensors  input_ids, hidden.<i> (HF's hidden_states, embeddings = 0), logits,
                                   in the dtype the model produced them
    floor/fixed/<n>.safetensors    the same prompts, run with a different attention implementation
    floor.json                     the noise floor (see `floor`)
    manifest.json                  SHA-256 and size of every file above, model and library versions
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

from . import floor as floor_mod
from .prompts import tokenize_sets


class OracleError(Exception):
    """The oracle can't run on this checkpoint; the run stops before any agent starts."""


def check_checkpoint(ckpt: Path, allow_remote_code: bool) -> dict:
    """Refuses what the oracle won't load: weights that aren't safetensors, and modelling code
    shipped with the checkpoint (`auto_map`), which would run on the host. Returns config.json."""
    cfg_path = ckpt / "config.json"
    if not cfg_path.is_file():
        raise OracleError(f"{ckpt} has no config.json")
    cfg = json.loads(cfg_path.read_text())
    auto_map = cfg.get("auto_map") or (cfg.get("text_config") or {}).get("auto_map")
    if auto_map:
        if not allow_remote_code:
            raise OracleError(f"config.json has auto_map {sorted(auto_map)}: the model needs remote modelling code, "
                              "which the oracle refuses by default; allow it (harness.toml, or --allow-remote-code) "
                              "to run it in a container")
        raise OracleError("running remote modelling code in a container with no network or credentials is not "
                          "built yet, so a checkpoint with auto_map can't be onboarded")
    if not any(ckpt.glob("*.safetensors")):
        raise OracleError(f"{ckpt} has no .safetensors weights; the oracle loads safetensors only")
    return cfg


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(out: Path, meta: dict) -> Path:
    """Checksums every file under `out` except the manifest itself, so a changed oracle file is
    detectable before the judge reads it."""
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
    manifest = {
        **meta,
        "files": {str(p.relative_to(out)): {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in files},
    }
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path


def verify_manifest(out: Path) -> list[str]:
    """Paths whose content no longer matches the manifest, or that are missing."""
    manifest = json.loads((out / "manifest.json").read_text())
    return [rel for rel, rec in manifest["files"].items()
            if not (out / rel).is_file() or sha256_file(out / rel) != rec["sha256"]]


def forward_dump(model, ids: list[int], path: Path) -> dict:
    """Runs one teacher-forced forward pass and writes its tensors in the dtype the model produced
    them (bf16 for a bf16 model, so nothing is rounded); returns them as float32 numpy arrays."""
    import torch
    from safetensors.torch import save_file

    with torch.no_grad():
        x = torch.tensor([ids], device=model.device)
        out = model(input_ids=x, output_hidden_states=True, use_cache=False)
    tensors = {"input_ids": x[0].to(torch.int64).cpu().contiguous(), "logits": out.logits[0].cpu().contiguous()}
    for i, h in enumerate(out.hidden_states):
        tensors[f"hidden.{i}"] = h[0].cpu().contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))
    return {k: (v.numpy() if k == "input_ids" else v.float().numpy()) for k, v in tensors.items()}


def set_attention(model, impl: str) -> None:
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation(impl)
    else:
        model.config._attn_implementation = impl


def run(ckpt: Path, out: Path, *, allow_remote_code: bool = False, max_tokens: int = 512,
        device: str = "auto") -> dict:
    """Records the reference and the floor for one checkpoint into `out`; returns the manifest.
    The floor's two runs differ only in the attention implementation (sdpa, then eager)."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    check_checkpoint(ckpt, allow_remote_code)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=False)
    sets = tokenize_sets(tok, max_tokens)
    (out / "prompts.json").write_text(json.dumps(sets) + "\n")
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, dtype=torch.bfloat16, use_safetensors=True, trust_remote_code=False,
        attn_implementation="sdpa", device_map=device)
    model.eval()
    reference = {name: [forward_dump(model, ids, out / "reference" / name / f"{n}.safetensors")
                        for n, ids in enumerate(prompts)] for name, prompts in sets.items()}
    set_attention(model, "eager")
    other = [forward_dump(model, ids, out / "floor" / "fixed" / f"{n}.safetensors")
             for n, ids in enumerate(sets["fixed"])]
    noise = floor_mod.floor([floor_mod.compare(r, o) for r, o in zip(reference["fixed"], other)])
    (out / "floor.json").write_text(json.dumps({"runs": ["sdpa", "eager"], **noise}, indent=2) + "\n")
    meta = {
        "checkpoint": str(ckpt),
        "model_type": json.loads((ckpt / "config.json").read_text()).get("model_type"),
        "dtype": "bfloat16",
        "max_tokens": max_tokens,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "host": platform.node(),
    }
    write_manifest(out, meta)
    return json.loads((out / "manifest.json").read_text())
