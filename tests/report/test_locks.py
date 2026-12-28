"""One program at a time."""

import errno
import threading
import time
from types import SimpleNamespace

import pytest

from validmetrics.report import locks


def test_the_second_one_waits(tmp_path):
    said = []

    def write(name, seconds):
        with locks.alone(tmp_path / "new" / ".lock"):
            said.append(f"{name} starts")
            time.sleep(seconds)
            said.append(f"{name} ends")

    first = threading.Thread(target=write, args=("first", 0.3))
    first.start()
    while not said:
        time.sleep(0.01)
    write("second", 0)
    first.join()
    assert said == ["first starts", "first ends", "second starts", "second ends"]


def test_an_error_frees_it(tmp_path, monkeypatch):
    monkeypatch.setattr(locks, "WAIT", 0)
    with pytest.raises(KeyError), locks.alone(tmp_path / ".lock"):
        raise KeyError
    with locks.alone(tmp_path / ".lock"):
        with pytest.raises(RuntimeError, match="busy"), locks.alone(tmp_path / ".lock"):
            pass


def windows(answers):
    """What Windows has instead of fcntl. ``answers`` are the errors that it raises, or None."""

    def locking(number, way, size):
        found = answers.pop(0) if way == "lock" else None
        if found:
            raise OSError(found, "Permission denied")

    return SimpleNamespace(LK_NBLCK="lock", LK_UNLCK="free", locking=locking)


def test_storage_without_locks_holds_nobody_back(tmp_path, monkeypatch):
    monkeypatch.setattr(locks, "WAIT", 0)
    monkeypatch.setattr(locks, "fcntl", None)
    monkeypatch.setattr(locks, "msvcrt", windows([errno.EINVAL, None, errno.EACCES]), raising=False)
    for _ in range(2):  # it can't lock a file, and then it can
        with locks.alone(tmp_path / ".lock"):
            pass
    with pytest.raises(RuntimeError, match="busy"), locks.alone(tmp_path / ".lock"):
        pass
    (tmp_path / "folder").mkdir()
    with locks.alone(tmp_path / "folder"):  # nor can such a storage open it to add something
        pass
