"""Checks: your settings, and your own ones."""

import pickle

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame01, pair01


def test_a_check_can_look_at_fewer_columns_than_the_model_gets():
    cur, ref = frame01(seed=1).assign(moved=0.0), frame01(seed=2).assign(moved=1.0)

    class Strict:
        """Refuses a table without all of its columns, as most models do."""

        classes_ = np.array([0, 1])

        def predict(self, X):
            assert list(X.columns) == ["a", "b", "c", "moved"]
            return (X["a"] + X["b"] > 0).astype(int)

    def run(change):
        checks = [change(c) for c in vm.full_suite().checks]
        return vm.Suite("Mine", checks).run(ds(cur), ds(ref), model=Strict())

    everything, fewer = run(lambda c: c), run(lambda c: c.ignore("moved"))
    one = run(lambda c: c.only("a"))
    for rep in (everything, fewer, one):
        assert rep.counts["error"] == 0, rep
    assert everything["FeatureDrift"].status != "pass" and fewer["FeatureDrift"].status == "pass"
    assert fewer["FeatureDrift"].summary.endswith("Left out: moved.")
    assert set(one["FeatureImportance"].features) == {"a"}
    for name in ("ClassificationQuality", "PredictionDrift"):
        assert everything[name].metrics == fewer[name].metrics == one[name].metrics
    typo = vm.FeatureDrift().ignore("mooved").run(ds(cur), ds(ref))
    assert typo.status == "error" and "'mooved' is not a column" in typo.summary
    assert "not a feature" in vm.FeatureDrift().only("y").run(ds(cur), ds(ref)).summary


def test_custom_check_and_broken_check():
    @vm.check("Row count", labels={"rows": ("Rows", "int")})
    def row_count(ctx):
        return {"rows": len(ctx.current)}

    @vm.check("Broken")
    def broken(ctx):
        raise RuntimeError("boom")

    cur, _ = pair01()
    rep = vm.Suite("Mine", [row_count().expect("rows", vm.gte(1000)), broken()]).run(cur)
    assert rep["row_count"].status == "pass" and rep["broken"].status == "error"
    with pytest.raises(vm.ValidationFailed, match="boom"):
        rep.raise_if_failed()


class Enough(vm.Check):
    """Never calls the ``__init__`` of the base, which is easy to forget."""

    name = "Enough rows"

    def __init__(self, least):
        self.least = least

    def measure(self, ctx):
        return vm.Measured({"rows": len(ctx.current)})

    def default_conditions(self, found):
        return [vm.Condition("rows", vm.gte(self.least))]


def test_your_own_check_without_the_init_of_the_base():
    checks = [Enough(10).named("One"), Enough(9999).require(), vm.DuplicateRows()]
    suite = vm.Suite("Mine", checks).without("DuplicateRows")
    for each in (suite, pickle.loads(pickle.dumps(suite))):
        assert [r.status for r in each.run(frame01(100)).results] == ["pass", "fail"]
    with pytest.raises(TypeError):
        vm.DuplicateRows("nonsense")


def test_a_result_prints_in_one_line():
    df = pd.DataFrame({"a": range(50), "b": [1, None] * 25})
    assert repr(vm.MissingValues().run(df)) == (
        "warn  Missing values: 1 of 2 columns has missing values. The worst is b at 50%."
    )
