"""Reading and writing result files safely: a write that fails keeps the old file, and a read refuses anything but a regular file."""
from __future__ import annotations

import errno
import hashlib
import os
import stat
import tempfile
from pathlib import Path


def publish_text(path: Path, text: str) -> None:
    """Writes `text` to a temporary file beside `path`, flushes it to disk, then renames it over
    `path`. A failed write (a full disk, a quota) leaves the previous file byte for byte as it was,
    and no temporary file behind. The new file keeps the old one's permission bits; a first write
    gets the usual 0666 less the umask."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        old = path.stat()
        mode = stat.S_IMODE(old.st_mode) if stat.S_ISREG(old.st_mode) else None
    except FileNotFoundError:
        mode = None
    if mode is None:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _open_regular(path: Path) -> int:
    """A blocking read descriptor for `path` if it is a regular file. It is opened without following a
    symlink and without blocking, then checked on the open descriptor, so a FIFO (which a plain read
    would wait on forever) or a file swapped for one after a check is refused with `NotRegular`."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.EMLINK):
            raise NotRegular(e.errno, f"{path} is a symlink") from e
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise NotRegular(f"{path} isn't a regular file")
        os.set_blocking(fd, True)
    except BaseException:
        os.close(fd)
        raise
    return fd


def copy_regular(src: Path, dst: Path, mode: int = 0o644, chunk: int = 1 << 20) -> tuple[str, int]:
    """Copies the regular file `src` to the new file `dst` (an existing path is refused) and returns
    the sha256 and size of what was written, so the hash is of the copy whoever owns or later changes
    `src`. `src` is opened as `read_regular` opens it. A failed copy leaves no `dst`."""
    fd = _open_regular(src)
    try:
        out = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        try:
            h, n = hashlib.sha256(), 0
            with os.fdopen(out, "wb") as f:
                while block := os.read(fd, chunk):
                    f.write(block)
                    h.update(block)
                    n += len(block)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(dst, mode)  # whatever the umask
        except BaseException:
            Path(dst).unlink(missing_ok=True)
            raise
        return h.hexdigest(), n
    finally:
        os.close(fd)


def sha256_regular(path: Path, chunk: int = 1 << 20) -> str:
    """The sha256 of the regular file `path`, read in blocks (a profile report can be large)."""
    fd = _open_regular(path)
    try:
        h = hashlib.sha256()
        while block := os.read(fd, chunk):
            h.update(block)
        return h.hexdigest()
    finally:
        os.close(fd)


class NotRegular(OSError):
    """The path is a symlink, FIFO, socket, device or directory, not a regular file."""


def read_regular(path: Path) -> bytes:
    """The bytes of `path` if it is a regular file (`_open_regular`)."""
    fd = _open_regular(path)
    try:
        with os.fdopen(fd, "rb", closefd=False) as f:
            return f.read()
    finally:
        os.close(fd)
