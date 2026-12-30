"""Drift of features, of the label and of statistics."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import block, ds, frame, pair01


def test_drift_is_found_and_named():
    cur, ref = pair01(shift=0.8)
    res = vm.FeatureDrift().run(cur, ref)
    assert res.status == "fail"
    assert res.metrics["drifted_features"] == 1
    assert res.blocks[0]["items"][0]["name"] == "a"
    assert vm.MultivariateDrift().run(cur, ref).status != "pass"


def test_unknown_method_is_reported_not_raised():
    cur, ref = pair01()
    res = vm.FeatureDrift(method="nope").run(cur, ref)
    assert res.status == "error" and "nope" in res.summary
    for check in (vm.FeatureDrift, vm.LabelDrift):
        for method, threshold in (("auto", np.nan), ({"num": "ks", "cat": "chi2"}, 5)):
            res = check(method, threshold).run(cur, ref)
            assert res.status == "error" and f"{threshold} is none" in res.summary


def test_a_measure_without_a_number_checked_nothing():
    """It used to say "no drift", whatever the data."""

    def only_for_a(ref, cur):
        return abs(ref.mean() - cur.mean()) if ref.min() < 0 else np.nan

    ref = pd.DataFrame({"a": np.arange(300.0) - 150, "b": np.arange(300.0)})
    cur = ref + 1000
    res = vm.FeatureDrift(only_for_a, threshold=1).run(vm.Dataset(cur), vm.Dataset(ref))
    assert res.status == "fail" and res.metrics["tested_features"] == 1
    assert res.left_out == {"b": "only_for_a gave no number"} and "strength.b" not in res.metrics
    sides = [vm.Dataset(df, "b", prediction="b2") for df in (cur.assign(b2=9), ref.assign(b2=8))]
    for check in (vm.FeatureDrift, vm.LabelDrift, vm.PredictionDrift):
        res = check(lambda ref, cur: np.nan, threshold=1).run(*sides)
        assert res.status == "skip" and "<lambda> gave no number" in res.summary, res


@pytest.mark.parametrize(
    "score,limit,drifted", [(1, 1, True), (0.99, 1, False), (0, 0, False), (0.01, 0, True)]
)
def test_all_drift_checks_agree_at_the_limit(score, limit, drifted):
    df = pd.DataFrame({"x": np.arange(300.0), "y": np.arange(300.0), "p": np.arange(300.0)})
    data = ds(df, features=["x"], prediction="p")
    for check in (vm.FeatureDrift, vm.LabelDrift, vm.PredictionDrift):
        res = check(lambda ref, cur: score, threshold=limit).run(data, data)
        assert (res.status != "pass") == drifted, res
        stable = "0 of 1 feature drifted" if check is vm.FeatureDrift else "is stable"
        assert (stable not in res.summary) == drifted, res.summary


@pytest.mark.parametrize("unit", [1e-300, 1e-200, 1, 1e200, 1e300])
def test_the_unit_does_not_matter(unit):
    """A float has no room for the square of 1e200, and that of 1e-200 is 0 to it. So a column that
    had moved was fine, or one that had not moved had drifted."""
    old, moved = frame(400, seed=1), frame(400, seed=1, shift=2.0)
    for df in (old, moved):
        df[["a", "b"]] *= unit
    same = old.sample(frac=1, random_state=0)
    for method in ("auto", "wasserstein", "energy", "t_test", "mmd"):
        check = vm.FeatureDrift(method, columns=["a", "b"])
        assert check.run(ds(same), ds(old)).status == "pass", method
        res = check.run(ds(moved), ds(old))
        assert res.status == "fail" and res.metrics["drifted_features"] == 1, method
    res = vm.StatisticsChange().run(ds(moved), ds(old))
    assert res.metrics["mean_shift.a"] == pytest.approx(2, abs=0.25)
    assert res.metrics["std.a"] == pytest.approx(unit, rel=0.15)


def test_the_last_digit_is_no_drift():
    """It changes when a number is worked out in another way, or goes through a file."""
    old, new = frame(400, seed=1), frame(400, seed=2)
    ulp = np.random.default_rng(0).integers(-4, 5, 400) * 2.0**-53
    before = old.assign(fixed=0.3, rate=np.where(old["a"] > 0, 0.3, 0.7), total=1.0, top=100.0)
    now = new.assign(fixed=0.1 + 0.2, rate=np.where(new["a"] > 0, 0.1 + 0.2, 0.7), total=1 + ulp)
    before["total"], before["top"] = 1 + ulp[::-1], np.minimum(100, 99 + old["b"].abs())
    now["top"] = np.minimum(100, 99 + new["b"].abs())
    now.loc[now["top"] == 100, "top"] = 100.00000000000001
    checks = [vm.FeatureDrift(), vm.NewCategories(), vm.OutOfRange(), vm.MultivariateDrift()]
    rep = vm.Suite("Drift", checks).run(ds(now), ds(before))
    assert rep.counts["pass"] == len(checks), rep
    moved = now.assign(fixed=0.31, top=now["top"] + 0.001)
    rep = vm.Suite("Drift", checks[:3]).run(ds(moved), ds(before))
    assert rep.counts["pass"] == 0, rep


def test_unique_names_are_no_drift():
    """The order of the rows must not leak into the codes of categories."""
    df = frame(1000).assign(name=[f"customer {i:04d}" for i in range(1000)])
    df = df.sample(frac=1, random_state=0)
    first, second = df.iloc[:500], df.iloc[500:]
    assert vm.MultivariateDrift().run(ds(second), ds(first)).metrics["domain_auc"] < 0.6
    assert vm.CorrelationChange().run(ds(second), ds(first)).status == "pass"


def test_columns_without_values_are_left_out():
    cur, ref = frame(seed=1), frame(seed=2)
    cur["a"], ref["b"] = np.nan, np.nan
    res = vm.OutOfRange().run(ds(cur), ds(ref))
    assert res.status == "skip" and "a (no values in the current data)" in res.summary
    ref["b"] = frame(seed=2)["b"]
    for check, left in ((vm.OutOfRange, ["a"]), (vm.PowerChange, ["a"]), (vm.FeatureDrift, ["a"])):
        res = check().run(ds(cur), ds(ref))
        assert res.status == "pass" and list(res.left_out) == left, res.summary
    assert vm.NewLabels().run(ds(cur.assign(y=None)), ds(ref)).summary == "No row has a label"


def test_a_rare_class_that_triples_is_noticed():
    def batch(share, n, **kw):
        rare = np.arange(n) < round(share * n)
        df = pd.DataFrame({"x": range(n), "y": np.where(rare, "fraud", "ok"), "p": rare * 0.8})
        return ds(df, features=["x"], **kw)

    before, now = batch(0.01, 5000), batch(0.03, 5000)
    res = vm.LabelDrift().run(now, before)
    assert res.metrics["strength"] < 1  # the distance alone sees nothing
    assert res.status == "warn" and res.metrics["class_change"] == pytest.approx(3)
    assert res.summary.startswith("The share of rows labelled fraud went from 1% to 3%.")
    assert vm.LabelDrift().run(before, now).metrics["class_change"] == pytest.approx(3)
    assert vm.LabelDrift().run(batch(0.0, 5000), before).status == "warn"  # it disappeared
    assert vm.LabelDrift().run(before, before).metrics["class_change"] == 1
    assert vm.LabelDrift().run(batch(0.03, 200), batch(0.01, 200)).status == "pass"  # by chance
    assert vm.LabelDrift(method="js").run(now, before).status == "pass"  # your method decides

    said = [batch(share, 5000, proba="p") for share in (0.03, 0.01)]
    res = vm.PredictionDrift().run(*said, positive="fraud")
    assert "rows predicted as fraud went from 1% to 3%" in res.summary


@pytest.mark.parametrize("side", ["now", "before"])
@pytest.mark.parametrize("rated", [0, 1, 300, 400])
def test_missing_probabilities_do_not_hide_a_shift(rated, side):
    """They say more than classes, but only when nearly all rows have some."""

    def batch(share, rated):
        yes = np.arange(400) < share * 400
        df = pd.DataFrame({"x": range(400), "p": np.where(yes, "yes", "no")})
        df["q"] = np.where(np.arange(400) < rated, np.where(yes, 0.9, 0.1), np.nan)
        return vm.Dataset(df, prediction="p", proba="q", features=["x"])

    rows = {"now": 400, "before": 400, side: rated}
    res = vm.PredictionDrift().run(batch(0.9, rows["now"]), batch(0.5, rows["before"]))
    what = "The predicted probability of yes" if rated == 400 else "The prediction"
    assert res.status == "fail" and res.summary.startswith(f"{what} shifted (")


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_a_few_predictions_do_not_speak_for_all(task):
    """Whichever side they are on. No row needs a label for this."""
    df = frame(200)
    said = df["y" if task == "classification" else "a"]

    def batch(first):
        rows = df[["b"]].assign(p=said.where(df.index < first))
        return vm.Dataset(rows, prediction="p", task=task)

    every, most, few, none = map(batch, (200, 190, 20, 0))
    assert vm.PredictionDrift().run(most, most).status == "pass"
    lost = "180 rows have no prediction and don't count."
    for sides, share, said in (
        ((few, every), "prediction_coverage", f"). {lost}"),
        ((every, few), "reference_prediction_coverage", f"). On the reference, {lost}"),
    ):
        res = vm.PredictionDrift().run(*sides)
        assert [c.metric for c in res.conditions if c.status != "pass"] == [share]
        assert res.status == "warn" and res.metrics[share] == 0.1 and said in res.summary
        moved = vm.PredictionDrift().expect(share, vm.gte(0.1))
        assert moved.run(*sides).status == "pass"
    assert vm.PredictionDrift().run(every, none).status == "skip"


def test_drift_of_numbers_has_no_classes():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": range(400), "y": rng.normal(size=400)})
    df["p"] = df["y"]
    for check in (vm.LabelDrift, vm.PredictionDrift):
        res = check().run(ds(df, prediction="p"), ds(df, prediction="p"))
        assert res.status == "pass" and "class_change" not in res.metrics


def test_averages_before_and_now():
    cur, ref = frame(seed=1, shift=1.0), frame(seed=2)
    check = vm.StatisticsChange().expect("mean.a", vm.near_reference(0.2))
    res = check.expect("mean_shift.a", vm.lt(0.5)).run(ds(cur), ds(ref))
    assert [c.status for c in res.conditions] == ["fail", "fail"]
    assert res.metrics["reference_mean.a"] == pytest.approx(ref["a"].mean())
    assert res.summary.startswith("The average of a moved most, from ")
    assert vm.StatisticsChange().run(ds(cur), ds(ref)).status == "info"
    empty = vm.StatisticsChange().run(ds(cur.assign(b=np.nan)), ds(ref.assign(b=np.nan)))
    assert empty.metrics["missing.b"] == empty.metrics["reference_missing.b"] == 1


def test_constant_reference_has_a_mean():
    result = vm.StatisticsChange().run(
        pd.DataFrame({"x": range(200)}), pd.DataFrame({"x": [0] * 200})
    )
    assert result.metrics["mean.x"] == 99.5 and result.metrics["reference_mean.x"] == 0
    assert result.metrics["mean_shift.x"] is None and "zero" in result.summary


def test_a_constant_column_that_did_not_move():
    old = pd.DataFrame({"same": [0.1] * 200, "x": np.arange(200) % 7})
    res = vm.StatisticsChange().run(old.head(130), old)
    assert res.metrics["std.same"] == res.metrics["mean_shift.same"] == 0
    assert res.summary.startswith("The average of x moved most") and "zero" not in res.summary
    assert vm.StatisticsChange().run(old, old).summary == "No average moved."
    # One that was constant and moved did so by more than any spread, so it comes first.
    res = vm.StatisticsChange().run(old.assign(same=0.2, x=old["x"] + 1), old)
    assert res.summary.startswith("The average of same moved, from 0.1 to 0.2.")
    assert [row[0] for row in res.blocks[0]["rows"]] == ["same", "x"]


def test_averages_that_moved_are_drawn():
    rng = np.random.default_rng(0)
    old, now = (pd.DataFrame(rng.normal(size=(2000, 3)), columns=list("abc")) for _ in range(2))
    now["a"], now["b"] = now["a"] + 2, now["b"] - 1
    res = vm.StatisticsChange().run(now, old)
    bars = block(res, "How far averages moved")["items"]
    assert [i["label"] for i in bars[:2]] == ["a", "b"] and bars[0]["value"] > bars[1]["value"] > 0
