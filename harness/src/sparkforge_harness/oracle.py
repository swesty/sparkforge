"""The oracle: before any agent starts, load the checkpoint in HF transformers and record, teacher
forced on the fixed and held-out prompt sets, the hidden state at every layer boundary and the final
logits, with a checksum manifest; then measure the reference's noise floor (spec
`model-onboarding`).

The fixed set goes to `out`, which agents can read but never change. The held-out set goes to
`judge_out`, which only the judge reads ("Held-out references are visible only to the judge"); the
two directories may not overlap, so mounting `out` in a sandbox exposes nothing held out.

out (agent-readable):
    prompts.json                     {"fixed": token ids per prompt} (what every engine is fed)
    reference/fixed/<n>.safetensors  input_ids, hidden.<i> (HF's hidden_states, embeddings = 0), logits,
                                     in the dtype the model produced them
    floor/fixed/<n>.safetensors      the same prompts, run with a different attention implementation
    floor.json                       the noise floor (see `floor`)
    manifest.json                    SHA-256 and size of every file above, model and library versions
judge_out (judge-only):
    prompts.json                     {"held_out": token ids per prompt}
    reference/held_out/<n>.safetensors
    manifest.json                    the same, for this directory

Each directory is built in a temporary sibling and swapped in only after the whole run succeeds,
so a failed run leaves the previous bundle as it was.
"""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import tempfile
import uuid
from pathlib import Path

from . import floor as floor_mod
from .prompts import tokenize_sets


# `from_pretrained(dtype=...)` arrived in transformers 4.56; before it the keyword reached the model
# constructor and failed. pyproject.toml declares the same minimum; this check covers an interpreter
# given by $SPARKFORGE_PYTHON, which runs against whatever that host installed.
MIN_TRANSFORMERS = (4, 56)


class OracleError(Exception):
    """The oracle can't run on this checkpoint; the run stops before any agent starts."""


def check_transformers(version: str) -> None:
    parts = []
    for p in version.split(".")[:2]:
        digits = "".join(c for c in p if c.isdigit()) if p else ""
        parts.append(int(digits) if digits else 0)
    if tuple(parts) < MIN_TRANSFORMERS:
        raise OracleError(f"transformers {version} is older than the oracle's minimum "
                          f"{'.'.join(map(str, MIN_TRANSFORMERS))}; upgrade it in this interpreter's environment")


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


def check_finite(tensors: dict, where: str) -> None:
    """A reference with NaN or inf can't be judged against, so it stops the oracle."""
    import numpy as np
    bad = [k for k, v in tensors.items() if k != "input_ids" and not np.isfinite(v).all()]
    if bad:
        raise OracleError(f"{where} has non-finite values in {', '.join(sorted(bad))}")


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


def check_outputs(out: Path, judge_out: Path) -> None:
    """The two directories may not be the same or nest, since anything under `out` may be shown to
    agents; and each may replace only an empty directory or an earlier oracle bundle."""
    a, b = out.resolve(), judge_out.resolve()
    if a == b or a in b.parents or b in a.parents:
        raise OracleError(f"--judge-out ({judge_out}) must be outside --out ({out}) and not contain it: "
                          "agents can read --out, and held-out references must stay out of their reach")
    for d in (out, judge_out):
        if d.exists() and (not d.is_dir() or (any(d.iterdir()) and not (d / "manifest.json").is_file())):
            raise OracleError(f"{d} exists and isn't an oracle bundle (no manifest.json), "
                              "so the oracle won't replace it")


def stage(dest: Path) -> Path:
    """A fresh temporary directory beside `dest`, so the final rename stays on one filesystem."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".{dest.name}.tmp-", dir=dest.parent))


def publish(staged: Path, dest: Path) -> None:
    """Moves a complete bundle into place; the previous one, if any, is removed only after."""
    old = None
    if dest.exists():
        old = Path(tempfile.mkdtemp(prefix=f".{dest.name}.old-", dir=dest.parent))
        dest.rename(old / "bundle")
    staged.rename(dest)
    if old is not None:
        shutil.rmtree(old)


def run(ckpt: Path, out: Path, judge_out: Path, *, allow_remote_code: bool = False, max_tokens: int = 512,
        device: str = "auto") -> dict:
    """Records the reference and the floor for one checkpoint: the fixed set into `out`, the
    held-out set into `judge_out`. Returns `out`'s manifest. The floor's two runs differ only in the
    attention implementation (sdpa, then eager). Nothing in either directory changes unless the
    whole run succeeds."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    check_transformers(transformers.__version__)
    check_checkpoint(ckpt, allow_remote_code)
    check_outputs(out, judge_out)
    staged = {}
    try:
        so = staged["out"] = stage(out)
        sj = staged["judge"] = stage(judge_out)
        tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=False)
        sets = tokenize_sets(tok, max_tokens)
        (so / "prompts.json").write_text(json.dumps({"fixed": sets["fixed"]}) + "\n")
        (sj / "prompts.json").write_text(json.dumps({"held_out": sets["held_out"]}) + "\n")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                ckpt, dtype=torch.bfloat16, use_safetensors=True, trust_remote_code=False,
                attn_implementation="sdpa", device_map=device)
        except Exception as e:  # any loader failure means no reference
            raise OracleError(f"HF transformers couldn't load {ckpt}, so no reference is available: "
                              f"{type(e).__name__}: {e}") from e
        model.eval()
        dirs = {"fixed": so, "held_out": sj}
        reference = {}
        for name, prompts in sets.items():
            reference[name] = [forward_dump(model, ids, dirs[name] / "reference" / name / f"{n}.safetensors")
                               for n, ids in enumerate(prompts)]
            for n, r in enumerate(reference[name]):
                check_finite(r, f"the {name} reference for prompt {n}")
        set_attention(model, "eager")
        other = [forward_dump(model, ids, so / "floor" / "fixed" / f"{n}.safetensors")
                 for n, ids in enumerate(sets["fixed"])]
        for n, o in enumerate(other):
            check_finite(o, f"the floor run for fixed prompt {n}")
        noise = floor_mod.floor([floor_mod.compare(r, o) for r, o in zip(reference["fixed"], other)])
        (so / "floor.json").write_text(json.dumps({"runs": ["sdpa", "eager"], **noise}, indent=2,
                                                  allow_nan=False) + "\n")
        meta = {
            "run": uuid.uuid4().hex,  # the same in both manifests, so a mismatched pair is detectable
            "checkpoint": str(ckpt),
            "model_type": json.loads((ckpt / "config.json").read_text()).get("model_type"),
            "dtype": "bfloat16",
            "max_tokens": max_tokens,
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "host": platform.node(),
        }
        write_manifest(sj, {**meta, "set": "held_out"})
        write_manifest(so, {**meta, "set": "fixed"})
        publish(sj, judge_out)
        publish(so, out)
    finally:
        for d in staged.values():
            if d.exists():
                shutil.rmtree(d)
    return json.loads((out / "manifest.json").read_text())
