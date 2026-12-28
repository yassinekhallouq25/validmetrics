"""Metrics of your own, next to the built-in ones."""

import json

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame


def right_answers(check):
    """Data on which every built-in score of this check is perfect."""
    if check is vm.ClassificationQuality:
        return ds(frame(300).assign(p=lambda d: d["y"]), prediction="p")
    amounts = frame(300).assign(y=lambda d: d["b"] + 9, p=lambda d: d["b"] + 9)
    return ds(amounts, prediction="p", task="regression")


BOTH = pytest.mark.parametrize("check", [vm.ClassificationQuality, vm.RegressionQuality])


def test_scorers_need_a_name_of_their_own():
    for name in ("f1", "f1.yes", "reference_accuracy", "noise.f1", "roc_auc.yes"):
        with pytest.raises(ValueError, match="Reserved"):
            vm.ClassificationQuality({name: lambda *_: 1})
    with pytest.raises(ValueError, match="Reserved"):
        vm.RegressionQuality({"rmse": lambda *_: 0})


@BOTH
@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan, None, pd.NA], ids=str)
def test_a_metric_without_a_value_never_passes(check, value):
    mine, data = {"extra": lambda *_: value}, right_answers(check)
    for op in (vm.gte(0.99), vm.lt(1), vm.between(-1e9, 1e9), vm.eq(np.inf)):
        res = check(mine).without_defaults().expect("extra", op).run(data)
        (limit,) = res.conditions
        assert res.status in ("warn", "fail") and limit.status in ("skip", "fail"), op
        # Results, exports and pages all say the same: there is no value, and why.
        assert res.metrics["extra"] is limit.value is None and "your function returned" in limit.why
        stored = json.loads(res._as_report().to_json())["checks"][0]
        assert stored["metrics"]["extra"] is stored["conditions"][0]["value"] is None
        assert stored["conditions"][0]["status"] == limit.status
        (gauge,) = res._as_report()._payload()["checks"][0]["gauges"]
        assert gauge["value"] is None and "your function returned" in gauge["limit"]
    alone = check(mine).run(data)
    assert alone.summary.endswith(
        "Extra has no value, because your function returned "
        + (f"{None if value is pd.NA else value}.")
    )


@BOTH
def test_an_infinite_metric_can_still_break_its_limit(check):
    """It did before, and a limit that no longer fails would be a step back."""
    endless = check({"extra": lambda *_: np.inf}).expect("extra", vm.lt(1))
    res = endless.run(right_answers(check))
    assert res.status == "fail" and res.accept == ""
    assert res.conditions[-1].why == "your function returned inf"


@BOTH
def test_a_metric_that_goes_wrong_is_named(check):
    def broken(*_):
        return 1 / 0

    data = right_answers(check)
    res = check({"extra": broken}).run(data)
    assert res.status == "error" and "'extra' failed: ZeroDivisionError" in res.summary
    res = check({"extra": lambda *_: [1, 2]}).run(data)
    assert res.status == "error" and "'extra' returned a list, not a number" in res.summary


def test_every_score_tells_how_many_rows_stand_behind_it():
    n = 1000
    df = frame(n).assign(p=lambda d: d["y"], when=pd.date_range("2026-01-01", periods=n))
    df.loc[:99, "y"] = None  # no label yet
    df.loc[90:139, "p"] = None  # no prediction, for forty of those with a label
    data = ds(df, prediction="p", datetime="when", features=["a", "b", "g"])
    amounts = df.assign(y=df["a"].where(df["y"].notna()), p=df["a"].where(df["p"].notna()))
    amounts = ds(amounts, prediction="p", task="regression", features=["a", "b", "g"])
    checks = {
        vm.ClassificationQuality(): data,
        vm.RegressionQuality(): amounts,
        vm.GroupFairness("g"): data,
        vm.WeakSegments(): data,
        vm.QualityOverTime(): data,
        vm.SegmentHeatmap("a", "g", bins=3): data,
    }
    for check, given in checks.items():
        found = check.run(given).metrics
        rows = found["total_rows"], found["missing_predictions"], found["evaluated_rows"]
        assert rows == (1000, 40, 860) and found["excluded_rows"] == 140, check.id
        assert found["label_coverage"] == 0.9, check.id
        assert found["prediction_coverage"] == pytest.approx(860 / 900), check.id
        assert vm.Suite("One", [check]).run(given).to_html()
    sizes = pd.DataFrame({"g": ["x"] * 400 + ["y"] * 400 + ["z"] * 20, "y": ["a", "b"] * 410})
    found = vm.GroupFairness("g").run(ds(sizes.assign(p=sizes["y"]), prediction="p")).metrics
    assert (found["evaluated_rows"], found["excluded_rows"]) == (800, 20)  # z is too small
    with pytest.raises(ValueError, match="Reserved"):
        vm.ClassificationQuality({"evaluated_rows": lambda *_: 1})
