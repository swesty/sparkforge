"""Which checkpoint a measurement came from. Standard library only, so `speedbar` can use it.

A checkpoint's identity is a SHA-256 over: its config.json, its safetensors index (when it has
one), and for each shard its path, size and the SHA-256 of its whole content. The shards are every
.safetensors file at the top of the checkpoint plus every file the index's `weight_map` names, which
may sit in a subdirectory; a name that leaves the checkpoint directory is refused. Every
weight byte counts, so two checkpoints get the same identity only if every shard is byte-identical.
That costs one sequential read of the weights each time an identity is taken (the oracle before and
after its run; the speed bar before and after its run, and once more per launch through the server's
own view when it sees the checkpoint at --vllm-root), which is small next to loading them.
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


class IdentityError(ValueError):
    """The checkpoint's index can't be read or names a shard outside the checkpoint."""


def shard_paths(ckpt: Path, index_bytes: bytes | None) -> list[str]:
    """The shards' paths relative to `ckpt`, sorted: the top-level .safetensors files and every
    file the index maps a tensor to."""
    names = {p.name for p in ckpt.glob("*.safetensors")}
    if index_bytes is not None:
        try:
            weight_map = json.loads(index_bytes).get("weight_map")
        except (ValueError, AttributeError) as e:
            raise IdentityError(f"model.safetensors.index.json isn't a readable index: {e}") from e
        if not isinstance(weight_map, dict) or not all(isinstance(v, str) for v in weight_map.values()):
            raise IdentityError("model.safetensors.index.json has no weight_map of tensor names to shard files")
        for rel in set(weight_map.values()):
            # The name is checked as written, not through symlinks: a Hugging Face cache snapshot
            # (snapshots/<rev>/) holds every shard as a symlink into ../../blobs/, and the identity
            # hashes what the link reads, so only a name that itself leaves the directory is refused.
            parts = Path(rel).parts
            if Path(rel).is_absolute() or not parts or ".." in parts:
                raise IdentityError(f"the index names a shard outside the checkpoint: {rel!r}")
            names.add(Path(rel).as_posix())
    return sorted(names)


def checkpoint_identity(ckpt: Path) -> dict:
    ckpt = Path(ckpt)
    index = ckpt / "model.safetensors.index.json"
    index_bytes = index.read_bytes() if index.is_file() else None
    rec = {
        "scheme": SCHEME,
        "config_sha256": _sha((ckpt / "config.json").read_bytes()),
        "index_sha256": _sha(index_bytes) if index_bytes is not None else None,
        "shards": [[rel, (ckpt / rel).stat().st_size, shard_digest(ckpt / rel)]
                   for rel in shard_paths(ckpt, index_bytes)],
    }
    rec["sha256"] = _sha(json.dumps(rec, sort_keys=True).encode())
    return rec
