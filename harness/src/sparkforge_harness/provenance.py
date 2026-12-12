"""Which checkpoint a measurement came from. Standard library only, so `speedbar` can use it.

A checkpoint's identity is a SHA-256 over a list of files, each as its path, size and the SHA-256 of
its whole content. Every name in one listing of the checkpoint's top level, and every file the
safetensors index's `weight_map` names (which may sit in a subdirectory; a name that leaves the
checkpoint directory is refused), is opened, symlinks followed, and hashed as a regular file, or the
call raises naming the path. The only entries left out are names starting with "." that don't end in
".safetensors" (never opened), and a directory under any name other than config.json, the index or a
`*.safetensors` name (listable or not: nothing in it is read). So a broken link, a directory, a FIFO or a vanished file where the checkpoint
has data fails the call instead of dropping out, and the identity covers the weights, the config and
the tokenizer files (tokenizer.json, tokenizer_config.json, tiktoken.model, chat_template.jinja and the
rest, whatever names a model uses), and also generation_config.json and any incidental file such as a
README: a change to any of them changes the identity. Every byte counts, so two checkpoints get the
same identity only if all those files are byte-identical. That costs one sequential read of the
checkpoint each time an identity is taken (the oracle twice, the speed bar twice per run), which is
small next to loading it.

Left as accepted risk: a non-data name replaced by a directory (tokenizer.json, say) drops out, so the
identity differs from the one taken while it was a file but not from a checkpoint that never had it;
a file added after the listing or changed while it is read is caught only by the second identity a
run takes before it publishes.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

SCHEME = "sha256-full/2"  # an identity taken another way (/1 left out the tokenizer, an older oracle's
# was sampled) never matches

CONFIG = "config.json"
INDEX = "model.safetensors.index.json"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class IdentityError(ValueError):
    """The checkpoint holds something that can't be identified: an unreadable index, a shard named
    outside the checkpoint, or a data path that isn't a regular file."""


def is_data_name(name: str) -> bool:
    """A top-level name a loader reads as checkpoint data, so it must be a regular file. A
    `*.safetensors` glob matches a dot-prefixed shard too, so the dot doesn't exempt one."""
    return name in (CONFIG, INDEX) or name.endswith(".safetensors")


def covered_paths(names, index_bytes: bytes | None) -> dict[str, bool]:
    """From one listing of the checkpoint's top level and the index's bytes (no filesystem access),
    each path the identity accounts for, with whether it must be a file: True for a data name and
    every file the index maps a tensor to, False for any other name not starting with ".", which
    may be a directory."""
    want = {n: is_data_name(n) for n in names if is_data_name(n) or not n.startswith(".")}
    if index_bytes is not None:
        try:
            weight_map = json.loads(index_bytes).get("weight_map")
        except (ValueError, AttributeError) as e:
            raise IdentityError(f"{INDEX} isn't a readable index: {e}") from e
        if not isinstance(weight_map, dict) or not all(isinstance(v, str) for v in weight_map.values()):
            raise IdentityError(f"{INDEX} has no weight_map of tensor names to shard files")
        for rel in set(weight_map.values()):
            # The name is checked as written, not through symlinks: a Hugging Face cache snapshot
            # (snapshots/<rev>/) holds every file as a symlink into ../../blobs/, and the identity
            # hashes what the link reads, so only a name that itself leaves the directory is refused.
            parts = Path(rel).parts
            if Path(rel).is_absolute() or not parts or ".." in parts:
                raise IdentityError(f"the index names a shard outside the checkpoint: {rel!r}")
            want[Path(rel).as_posix()] = True
    return want


def _open(path: Path):
    """`path` opened for reading, symlinks followed, if it is a regular file; None if it is a
    directory; otherwise raises naming it. The type comes from the open descriptor, so what is
    checked is what is read, and O_NONBLOCK keeps a FIFO from blocking the open (it is refused
    unread). A directory the caller can't open because it can't list it (mode 0111, say) is still
    a directory: its type then comes from `os.stat`, which needs no read permission on it, and
    nothing in it is read either way."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{path} is missing or a broken link, so the checkpoint is incomplete") from e
    except PermissionError as e:
        try:
            if stat.S_ISDIR(os.stat(path).st_mode):
                return None
        except OSError:
            pass
        raise IdentityError(f"{path} can't be opened ({e.strerror}), so the checkpoint can't be identified") from e
    except OSError as e:
        raise IdentityError(f"{path} can't be opened ({e.strerror}), so the checkpoint can't be identified") from e
    mode = os.fstat(fd).st_mode
    if stat.S_ISREG(mode):
        return os.fdopen(fd, "rb")
    os.close(fd)
    if stat.S_ISDIR(mode):
        return None
    raise IdentityError(f"{path} is neither a file nor a directory, so the checkpoint can't be identified")


def checkpoint_identity(ckpt: Path) -> dict:
    ckpt = Path(ckpt)
    names = os.listdir(ckpt)  # the one listing: every name in it is accounted for below or the call fails
    if CONFIG not in names:
        raise FileNotFoundError(f"{ckpt} has no config.json file, so it isn't a checkpoint")
    index_bytes = None
    if INDEX in names:  # present in any form: a broken link or a directory fails, it isn't "no index"
        f = _open(ckpt / INDEX)
        if f is None:
            raise IdentityError(f"{ckpt / INDEX} is a directory, not a file")
        with f:
            index_bytes = f.read()
    # The index is recorded from the same bytes its shard list came from, so an index replaced while
    # the files are read can't pair one version's digest with the other's shards.
    files = []
    for rel, must_be_file in covered_paths(names, index_bytes).items():
        if rel == INDEX:
            continue
        f = _open(ckpt / rel)
        if f is None:
            if must_be_file:
                raise IdentityError(f"{ckpt / rel} is a directory, not a file")
            continue  # the only entry left out after an open: a directory under a name no loader reads
        with f:
            files.append([rel, os.fstat(f.fileno()).st_size, hashlib.file_digest(f, "sha256").hexdigest()])
    if index_bytes is not None:
        files.append([INDEX, len(index_bytes), _sha(index_bytes)])
    rec = {"scheme": SCHEME, "files": sorted(files)}
    rec["sha256"] = _sha(json.dumps(rec, sort_keys=True).encode())
    return rec
