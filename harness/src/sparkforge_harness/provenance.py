"""Which checkpoint a measurement came from. Standard library only, so `speedbar` can use it.

A checkpoint's identity is a SHA-256 over a list of files, each as its path, size and the SHA-256 of
its whole content: every regular file at the top of the checkpoint (symlinks followed, names
starting with "." left out unless they end in ".safetensors", which the oracle's own scan reads) and
every file the safetensors index's `weight_map` names, which may sit
in a subdirectory; a name that leaves the checkpoint directory is refused. config.json must be a
file (or a symlink to one) and its bytes are always in the identity, and a broken symlink (a cache
blob deleted from under a snapshot) is refused rather than left out. So the identity covers the weights, the config and the tokenizer files (tokenizer.json,
tokenizer_config.json, tiktoken.model, chat_template.jinja and the rest, whatever names a model
uses), and also generation_config.json and any incidental file such as a README: a change to any of
them changes the identity. Every byte counts, so two checkpoints get the same identity only if all
those files are byte-identical. That costs one sequential read of the checkpoint each time an
identity is taken (the oracle twice, the speed bar twice per run), which is small next to loading it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCHEME = "sha256-full/2"  # an identity taken another way (/1 left out the tokenizer, an older oracle's
# was sampled) never matches


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class IdentityError(ValueError):
    """The checkpoint's index can't be read or names a shard outside the checkpoint."""


def covered_paths(ckpt: Path, index_bytes: bytes | None) -> list[str]:
    """The paths, relative to `ckpt` and sorted, of the files the identity covers: every regular
    file at the top of the checkpoint whose name doesn't start with "." (or ends in ".safetensors",
    since a `*.safetensors` glob matches a dot-prefixed shard) and every file the index
    maps a tensor to. A broken symlink is listed too, so reading it fails instead of the file it
    stood for silently dropping out."""
    names = {p.name for p in ckpt.iterdir()
             if (not p.name.startswith(".") or p.name.endswith(".safetensors"))
             and (p.is_file() or (p.is_symlink() and not p.exists()))}
    if index_bytes is not None:
        try:
            weight_map = json.loads(index_bytes).get("weight_map")
        except (ValueError, AttributeError) as e:
            raise IdentityError(f"model.safetensors.index.json isn't a readable index: {e}") from e
        if not isinstance(weight_map, dict) or not all(isinstance(v, str) for v in weight_map.values()):
            raise IdentityError("model.safetensors.index.json has no weight_map of tensor names to shard files")
        for rel in set(weight_map.values()):
            # The name is checked as written, not through symlinks: a Hugging Face cache snapshot
            # (snapshots/<rev>/) holds every file as a symlink into ../../blobs/, and the identity
            # hashes what the link reads, so only a name that itself leaves the directory is refused.
            parts = Path(rel).parts
            if Path(rel).is_absolute() or not parts or ".." in parts:
                raise IdentityError(f"the index names a shard outside the checkpoint: {rel!r}")
            names.add(Path(rel).as_posix())
    return sorted(names)


INDEX = "model.safetensors.index.json"


def checkpoint_identity(ckpt: Path) -> dict:
    ckpt = Path(ckpt)
    if not (ckpt / "config.json").is_file():  # a symlink to a file is one; a directory isn't
        raise FileNotFoundError(f"{ckpt} has no config.json file, so it isn't a checkpoint")
    index = ckpt / INDEX
    index_bytes = index.read_bytes() if index.is_file() else None
    # The index is recorded from the same bytes its shard list came from, so an index replaced while
    # the files are read can't pair one version's digest with the other's shards.
    files = []
    for rel in covered_paths(ckpt, index_bytes):
        if rel == INDEX:
            continue
        try:
            files.append([rel, (ckpt / rel).stat().st_size, file_digest(ckpt / rel)])
        except FileNotFoundError as e:
            raise FileNotFoundError(f"{ckpt / rel} is missing or a broken link, so the checkpoint is incomplete") from e
    # Checked again after the read: a config.json removed after the check above would otherwise
    # leave an identity that never read it.
    if "config.json" not in (f[0] for f in files):
        raise FileNotFoundError(f"{ckpt} has no config.json file, so it isn't a checkpoint")
    if index_bytes is not None:
        files.append([INDEX, len(index_bytes), _sha(index_bytes)])
    rec = {"scheme": SCHEME, "files": sorted(files)}
    rec["sha256"] = _sha(json.dumps(rec, sort_keys=True).encode())
    return rec
