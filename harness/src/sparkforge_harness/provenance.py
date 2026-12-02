"""Which checkpoint a measurement came from. Standard library only, so `speedbar` can use it.

A checkpoint's identity is a SHA-256 over: its config.json, its safetensors index (when it has
one), and for each .safetensors shard its name, size, header and a sample of its tensor data (the
first and last MiB after the header). The sample tells apart two fine-tunes with the same shapes,
whose config, names and sizes all match, without reading every weight. It is a sample, not a
full-content hash: two checkpoints that differ only in the middle of every shard would collide.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

SAMPLE = 1 << 20
MAX_HEADER = 100 << 20  # the safetensors format's own limit on the header


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def shard_digest(path: Path) -> str:
    h = hashlib.sha256()
    size = path.stat().st_size
    with path.open("rb") as f:
        raw = f.read(8)
        header_len = struct.unpack("<Q", raw)[0] if len(raw) == 8 else 0
        start = min(8 + min(header_len, MAX_HEADER), size)
        h.update(raw)
        h.update(f.read(start - len(raw)) if start > len(raw) else b"")
        f.seek(start)
        h.update(f.read(SAMPLE))
        f.seek(max(start, size - SAMPLE))
        h.update(f.read(SAMPLE))
    return h.hexdigest()


def checkpoint_identity(ckpt: Path) -> dict:
    ckpt = Path(ckpt)
    index = ckpt / "model.safetensors.index.json"
    rec = {
        "config_sha256": _sha((ckpt / "config.json").read_bytes()),
        "index_sha256": _sha(index.read_bytes()) if index.is_file() else None,
        "shards": [[p.name, p.stat().st_size, shard_digest(p)] for p in sorted(ckpt.glob("*.safetensors"))],
    }
    rec["sha256"] = _sha(json.dumps(rec, sort_keys=True).encode())
    return rec
