"""Keep two programs from writing the same files at the same time."""

from __future__ import annotations

import errno
import time
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator

try:
    import fcntl
except ImportError:  # on Windows
    fcntl = None
    import msvcrt

WAIT = 60  # seconds for the other program to finish
_TAKEN = {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}


@contextmanager
def alone(path: Path) -> Iterator[None]:
    """Only one program at a time gets past this. Another one waits, and stops with an error when
    that takes too long.

    path: an empty file that stands for what is written. The system frees it when a program ends,
          also after a crash. Some network drives can't lock a file, and nobody has to wait there
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    file = _opened(path)
    if file is None:
        yield
        return
    with file:
        end = time.monotonic() + WAIT
        while not _locked(file):
            if time.monotonic() >= end:
                raise RuntimeError(
                    f"{path.parent} is busy: another program has been writing there for {WAIT} "
                    "seconds. Try again when it is done."
                )
            time.sleep(0.1)
        try:
            yield
        finally:
            _unlock(file)


def _opened(path: Path):
    try:
        return path.open("a+b")
    except OSError:
        return None


def _locked(file: BinaryIO) -> bool:
    """Whether this program has the file now, or there is no way to lock it."""
    try:
        if fcntl:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as e:
        return e.errno not in _TAKEN
    return True


def _unlock(file: BinaryIO):
    try:
        if fcntl:
            fcntl.flock(file, fcntl.LOCK_UN)
        else:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
    except OSError:  # there was nothing to lock with
        pass
