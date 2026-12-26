"""All features at once."""

import pytest

import validmetrics as vm
from samples import pair01


def test_the_cores_are_counted_in_silence(monkeypatch, capsys, recwarn):
    """Where Windows doesn't tell joblib how many there are, it prints a traceback."""

    def gone(*args, **kw):
        raise FileNotFoundError("The system cannot find the file specified")

    inside = pytest.importorskip("joblib.externals.loky.backend.context")
    monkeypatch.setattr(inside, "physical_cores_cache", None, raising=False)
    monkeypatch.setattr("subprocess.run", gone)
    assert vm.MultivariateDrift().run(*pair01()).status == "pass"
    assert capsys.readouterr().err == "" and not recwarn.list
