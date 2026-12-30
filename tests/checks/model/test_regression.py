"""Scores and errors of amounts."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

import validmetrics as vm
from samples import block, ds


def test_regression():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.normal(size=(1200, 3)), columns=list("abc"))
    d["y"] = d["a"] * 3 + rng.normal(0, 0.3, 1200)
    m = LinearRegression().fit(d[list("abc")][:600], d["y"][:600])
    rep = vm.full_suite().run(vm.Dataset(d[600:], "y"), vm.Dataset(d[:600], "y"), model=m)
    assert rep.counts["error"] == 0, rep
    assert rep["RegressionQuality"].status == "pass" and rep["BaselineComparison"].status == "pass"
    assert "ConfusionMatrix" not in rep.to_frame()["check"].tolist()


def test_predicted_against_actual():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=900), "when": pd.date_range("2026-01-01", periods=900)})
    df["y"] = df["x"] * 3 + 10
    df["p"] = df["y"] + rng.normal(size=900)
    now, before = (ds(df, name=n, prediction="p", datetime="when") for n in ("New", "Old"))
    chart = vm.RegressionQuality().run(now, before).blocks[1]
    assert chart["type"] == "points" and chart["diagonal"]
    assert [q["name"] for q in chart["series"]] == ["Old", "New", "Average prediction"]
    dots = np.array(chart["series"][1]["points"])
    assert dots.shape == (400, 2) and set(dots[:, 0]) <= set(df["y"])
    bare = vm.RegressionQuality().run(now, before, examples=False).blocks[1]
    assert bare["type"] == "line" and len(bare["series"]) == 1  # no dots, which are rows
    assert len(bare["series"][0]["points"]) == 10
    over_time = vm.QualityOverTime().run(now).blocks[1]
    assert [q["name"] for q in over_time["series"]] == ["Predicted", "Actual"]
    said, true = (np.array(q["points"])[:, 1] for q in over_time["series"])
    assert np.abs(said - true).max() < 0.5


def test_regression_groups_that_lean():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=2000), "g": rng.choice(["p", "q"], 2000)})
    df["y"] = df["x"] * 2 + 10
    df["pred"] = df["y"] + rng.normal(0, 1, 2000) + np.where(df["g"] == "q", 1.5, -1.5)
    res = vm.RegressionErrors().run(ds(df, prediction="pred"))
    views = {v["name"]: v["blocks"][0]["items"][0]["label"] for v in block(res, "Groups")["items"]}
    assert "g is q" in views["Too high"] and "g is p" in views["Too low"]
    always_high = df.assign(pred=df["y"] + 1)
    assert vm.RegressionErrors().run(ds(always_high, prediction="pred")).status == "warn"


def amounts(y, p):
    df = pd.DataFrame({"x": range(len(y)), "y": y, "p": p})
    return ds(df, prediction="p", task="regression")


def test_mape_discloses_zero_targets():
    ds = amounts([0] * 99 + [10], [100] * 99 + [10])
    check = vm.RegressionQuality().expect("mape", vm.lt(0.01))
    r = check.run(ds)
    assert r.status == "warn" and r.metrics["mape"] == 0
    assert r.metrics["mape_coverage"] == 0.01 and "1 of 100" in r.summary
    assert check.expect("mape_coverage", vm.gte(0.9)).run(ds).status == "fail"
    empty = check.run(amounts([0] * 100, [2] * 100))
    assert empty.metrics["mape"] is None and empty.status != "pass"


def test_mape_of_a_reference_with_zero_targets():
    now, before = amounts([10] * 100, [10] * 100), amounts([0] * 99 + [10], [100] * 99 + [10])
    check = vm.RegressionQuality()
    absolute = check.expect("mape", vm.lt(0.1)).run(now, before)
    assert absolute.status == "pass" and "On the reference" not in absolute.summary
    drop = vm.no_worse_than_reference(0.1, higher_is_better=False)
    res = vm.RegressionQuality().expect("mape", drop).run(now, before)
    assert [c.metric for c in res.conditions if c.status == "warn"] == ["reference_mape_coverage"]
    assert "On the reference, the MAPE rests on 1 of 100 rows, because nothing is" in res.summary


def test_a_limit_on_the_mape_of_the_reference():
    """It rests on a single row there as well, whether the limit is on it or compares with it."""
    now, few = amounts([10] * 100, [10] * 100), amounts([0] * 99 + [10], [10] * 100)
    check = vm.RegressionQuality().expect("reference_mape", vm.lt(0.01))
    res = check.run(now, few)
    assert res.status == "warn" and "On the reference, the MAPE rests on 1 of 100" in res.summary
    assert [c.metric for c in res.conditions if c.status == "warn"] == ["reference_mape_coverage"]
    assert check.run(now, now).status == "pass"
    alone = check.run(now)
    assert alone.status == "warn" and "could not be tested" in alone.summary
    allowed = check.expect("reference_mape_coverage", vm.gte(0.01))
    assert allowed.run(now, few).status == "pass"


def test_error_directions():
    y = np.arange(12)
    high = vm.RegressionErrors().run(amounts(y, y + 1))
    assert [v["name"] for v in high.blocks[-1]["items"]] == ["Too high"]
    perfect = vm.RegressionErrors().run(amounts(y, y))
    assert "zero" in perfect.summary and len(perfect.blocks) == 1


def test_observed_bias_is_separate_from_significance():
    y = np.arange(4)
    d = amounts(y, y + [3, 3, 3, -1])
    r = vm.RegressionErrors().expect("relative_bias", vm.lt(0.1)).run(d)
    assert r.status == "fail" and r.metrics["relative_bias"] == pytest.approx(0.8)
    assert r.metrics["confirmed_relative_bias"] == 0 and r.metrics["bias_p_value"] > 0.01
    views = r.blocks[-1]["items"]
    assert [len(v["blocks"][0]["rows"]) for v in views] == [3, 1]


@pytest.mark.parametrize("off", [1.0, 0.0])
def test_one_row_tells_nothing_about_chance(off):
    df = pd.DataFrame({"x": [1], "y": [5.0], "p": [5.0 + off]})
    data = vm.Dataset(df, "y", prediction="p", task="regression")
    res = vm.RegressionErrors().run(data)
    assert res.status == "info" and res.metrics["bias"] == res.metrics["relative_bias"] == off
    for name in ("bias_p_value", "confirmed_relative_bias", "lean_is_real"):
        assert res.metrics[name] is None
        limited = vm.RegressionErrors().expect(name, vm.gte(0)).run(data)
        assert limited.status == "warn" and "one row can't tell" in limited.summary
    assert "single row" in res.summary


def test_a_typical_error_that_doubled():
    """Five huge errors, there before and now, decide the RMSE."""

    def side(seed, wide):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame({"a": rng.normal(size=2000), "y": rng.normal(100, 20, 2000)})
        df["p"] = df["y"] + rng.normal(0, wide, 2000)
        df.loc[:4, "p"] += 150
        return vm.Dataset(df, "y", prediction="p", features=["a"], task="regression")

    assert vm.RegressionQuality().run(side(0, 2), side(1, 2)).status == "pass"
    res = vm.RegressionQuality().run(side(0, 5), side(1, 2))
    assert res.status == "warn"
    assert {c.metric for c in res.conditions if c.status != "pass"} == {"mae"}
    mine = vm.RegressionQuality().expect("rmse", vm.lt(100))
    assert mine.run(side(0, 5), side(1, 2)).status == "warn"


def test_errors_as_a_share_of_all_amounts():
    res = vm.RegressionQuality().run(amounts([0, 0, 100, 300] * 30, [10, 0, 100, 270] * 30))
    assert res.metrics["wape"] == pytest.approx(40 / 400)
    assert vm.RegressionQuality().run(amounts([0] * 50, [1] * 50)).metrics["wape"] is None


def test_a_model_that_plays_safe():
    rng = np.random.default_rng(0)
    x = rng.normal(100, 20, 3000)
    df = pd.DataFrame({"z": rng.random(3000), "y": x + rng.normal(0, 3, 3000)})
    fine = vm.RegressionErrors().run(ds(df.assign(p=x), prediction="p"))
    assert fine.status == "pass" and fine.metrics["lean_by_size"] == 0
    safe = vm.RegressionErrors().run(ds(df.assign(p=100 + (x - 100) / 2), prediction="p"))
    assert safe.metrics["lean_by_size"] > 0.3 and safe.status == "warn"
    assert "plays safe: small predictions are too high" in safe.summary
    line = block(safe, "Average error, from small to large")["series"][0]["points"]
    assert len(line) == 10 and line[0][1] > 0 > line[-1][1]
    few = vm.RegressionErrors().run(ds(df[:50].assign(p=x[:50]), prediction="p"))
    assert few.metrics["lean_by_size"] is None


@pytest.mark.parametrize("offset", [2**60, -(2**60)])
@pytest.mark.parametrize("vary", [1, 2])
def test_wape_uses_original_amounts(offset, vary):
    x = np.arange(1000)
    y = offset + x % vary
    data = ds(pd.DataFrame({"x": x, "y": y, "p": y + 1}), prediction="p", task="regression")
    result = vm.RegressionQuality().expect("wape", vm.lt(0.01)).run(data)
    assert result.status == "pass"
    assert result.metrics["wape"] == pytest.approx(1 / abs(offset), abs=0)
