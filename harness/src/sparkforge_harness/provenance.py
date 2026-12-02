"""Which checkpoint a measurement came from. Standard library only, so `speedbar` can use it.

A checkpoint's identity is a SHA-256 over: its config.json, its safetensors index (when it has
one), and for each .safetensors shard its name, size and the SHA-256 of its whole content. Every
weight byte counts, so two checkpoints get the same identity only if every shard is byte-identical.
That costs one sequential read of the weights each time an identity is taken (the oracle once, the
speed bar once per run), which is small next to loading them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCHEME = "sha256-full/1"  # an identity taken another way (an older oracle's sampled one) never matches


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def shard_digest(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint_identity(ckpt: Path) -> dict:
    ckpt = Path(ckpt)
    index = ckpt / "model.safetensors.index.json"
    rec = {
        "scheme": SCHEME,
        "config_sha256": _sha((ckpt / "config.json").read_bytes()),
        "index_sha256": _sha(index.read_bytes()) if index.is_file() else None,
        "shards": [[p.name, p.stat().st_size, shard_digest(p)] for p in sorted(ckpt.glob("*.safetensors"))],
    }
    rec["sha256"] = _sha(json.dumps(rec, sort_keys=True).encode())
    return rec
