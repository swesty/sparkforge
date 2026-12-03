"""Reading and writing result files safely: a write that fails keeps the old file, and a read refuses anything but a regular file."""
from __future__ import annotations

import errno
import os
import stat
import tempfile
from pathlib import Path


def publish_text(path: Path, text: str | bytes, mode: int | None = None) -> None:
    """Writes `text` to a temporary file beside `path`, flushes it to disk, then renames it over
    `path`. A failed write (a full disk, a quota) leaves the previous file byte for byte as it was,
    and no temporary file behind. The new file keeps the old one's permission bits; a first write
    gets the usual 0666 less the umask. `mode`, when given, is the new file's mode whatever was there."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode is None:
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
        with os.fdopen(fd, "wb") as f:
            f.write(text if isinstance(text, bytes) else text.encode("utf-8"))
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


class NotRegular(OSError):
    """The path is a symlink, FIFO, socket, device or directory, not a regular file."""


def read_regular(path: Path) -> bytes:
    """The bytes of `path` if it is a regular file. It is opened without following a symlink and
    without blocking, then checked on the open descriptor, so a FIFO (which a plain read would wait
    on forever) or a file swapped for one after a check is refused with `NotRegular`."""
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
        with os.fdopen(fd, "rb", closefd=False) as f:
            return f.read()
    finally:
        os.close(fd)
