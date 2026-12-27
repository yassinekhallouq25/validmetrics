"""All features at once."""

import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_info, threadpool_limits

import validmetrics as vm
from samples import ds, frame01, pair01


def test_the_cores_are_counted_in_silence(monkeypatch, capsys, recwarn):
    """Where Windows doesn't tell joblib how many there are, it prints a traceback."""

    def gone(*args, **kw):
        raise FileNotFoundError("The system cannot find the file specified")

    inside = pytest.importorskip("joblib.externals.loky.backend.context")
    monkeypatch.setattr(inside, "physical_cores_cache", None, raising=False)
    monkeypatch.setattr("subprocess.run", gone)
    assert vm.MultivariateDrift().run(*pair01()).status == "pass"
    assert capsys.readouterr().err == "" and not recwarn.list


def test_it_works_on_one_core(monkeypatch):
    """Several threads wait for each other when the machine is busy: that took 36 s, not 2."""

    seen, fit = [], HistGradientBoostingClassifier.fit

    def threads():
        return {p["num_threads"] for p in threadpool_info() if p["user_api"] == "openmp"}

    def watched(self, X, y):
        seen.append(threads())
        return fit(self, X, y)

    monkeypatch.setattr(HistGradientBoostingClassifier, "fit", watched)
    with threadpool_limits(2, "openmp"):
        vm.MultivariateDrift().run(*pair01())
        assert seen == [{1}, {1}] and threads() == {2}


def test_the_feature_that_gives_it_away_knows():
    cur, ref = pair01()
    assert not vm.MultivariateDrift().run(cur, ref).features
    res = vm.MultivariateDrift().run(ds(frame01(seed=1, shift=2)), ref)
    assert "a gives it away most" in res.summary and list(res.features) == ["a"]


def test_it_also_knows_under_a_number_or_as_a_text():
    old, new = (frame01(600, seed=s).assign(note="all is fine") for s in (1, 2))
    numbered = {"a": 0, "b": 1}
    moved = [df.rename(columns=numbered) for df in (new.assign(a=new["a"] + 2), old)]
    res = vm.MultivariateDrift().run(*map(ds, moved))
    assert "0 gives it away most" in res.summary and list(res.features) == ["0"]
    texts = [ds(df, text_features="note") for df in (new.assign(note="all is very fine"), old)]
    res = vm.MultivariateDrift().run(*texts)
    assert "note: length gives it away most" in res.summary
    assert res.features["note"][0][0].startswith("Length: Tells the two datasets apart")
