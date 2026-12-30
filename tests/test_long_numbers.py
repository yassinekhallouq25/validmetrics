"""Numbers so long that a careless step loses their last digits. Then a check passes that should
not.

Most of these come from a review of all checks before 0.14.3 was released."""

import json

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm

LONG = 2**60  # a float only knows every 256th whole number there
X = 1e12 + np.arange(400) * 10


def amounts(y, p, **more):
    df = pd.DataFrame({"x": np.arange(len(y)), "y": y, "p": p, **more})
    return vm.Dataset(df, "y", prediction="p", task="regression", features=["x"])


def codes(base, step):
    """Two classes that are 4 apart, in every role that a column can have."""
    v = base + (np.arange(400) % 2) * 4 + step
    df = pd.DataFrame({"x": v, "y": v, "p": v, "id": v})
    roles = dict(prediction="p", index="id", task="classification", cat_features=["x"])
    return vm.Dataset(df, "y", **roles)


# ---- a reference changes nothing about the current data ----


@pytest.mark.parametrize("stored", ["float64", "float32"])
def test_a_reference_does_not_change_the_scores(stored):
    now = amounts(X, X + 0.5)
    for ref in (None, amounts(X.astype(stored), X.astype(stored))):
        res = vm.RegressionQuality().expect("rmse", vm.lt(0.1)).run(now, ref)
        assert res.status == "fail" and res.metrics["rmse"] == 0.5
        res = vm.RegressionErrors().run(now, ref)
        assert res.status == "warn" and res.metrics["bias"] == 0.5


def test_a_reference_makes_no_rows_equal():
    old = pd.DataFrame({"x": X})
    res = vm.RowOverlap().run(old + 0.5, old)
    assert res.status == "pass" and res.metrics["overlap_rows"] == 0 and not res.fix
    assert vm.RowOverlap().run(old, old).metrics["overlap_rows"] == 400


@pytest.mark.parametrize("base", [0.0, 1e12, 1e15])
def test_a_reference_hides_no_new_ids_and_classes(base):
    now, old = codes(base, 0.5), codes(base, 0.0)
    assert vm.IndexOverlap().run(now, old).metrics["shared_ids"] == 0
    assert vm.NewLabels().run(now, old).metrics["new_labels"] == 2
    for check in (vm.NewCategories(), vm.LabelDrift(), vm.PredictionDrift(), vm.FeatureDrift()):
        assert check.run(now, old).status == "fail", check.id
        assert check.run(old, old).status == "pass", check.id


def test_true_is_still_one():
    """The only thing that a reference may change about how a label is stored."""
    df = pd.DataFrame({"x": range(200), "y": [1, 0] * 100, "p": [1, 0] * 100})
    now = df.astype({"y": bool, "p": bool})
    for sides in ((now, df), (df, now)):
        sides = [vm.Dataset(d, "y", prediction="p", task="classification") for d in sides]
        for check in (vm.NewLabels(), vm.LabelDrift(), vm.PredictionDrift()):
            assert check.run(*sides).status == "pass", check.id
        assert vm.ClassificationQuality().run(*sides).metrics["f1"] == 1


# ---- a small move far from zero ----


@pytest.mark.parametrize("base", [0, 1e6, 1e12, -1e12])
@pytest.mark.parametrize("n", [400, 2000])  # up to 1,000 values could be a list of categories
def test_drift_far_from_zero(base, n):
    old = pd.DataFrame({"x": base + np.linspace(0, 0.3, n)})
    now, again = old + 0.5, old.sample(frac=1, random_state=0)
    res = vm.OutOfRange().run(now, old)
    assert res.status == "fail" and res.metrics["outside_values"] == n
    moved = vm.StatisticsChange().expect("mean_shift.x", vm.lt(0.1))
    res = moved.run(now, old)
    assert res.status == "fail" and res.metrics["mean_shift.x"] == pytest.approx(5.76, abs=0.05)
    assert moved.run(again, old).metrics["mean_shift.x"] == 0
    for method in ("auto", "wasserstein", "energy", "ks", "t_test", "psi"):
        assert vm.FeatureDrift(method).run(now, old).status == "fail", method
        assert vm.FeatureDrift(method).run(again, old).status == "pass", method


def test_one_absurd_value_does_not_hide_a_move():
    old = pd.DataFrame({"x": 1e12 + np.linspace(0, 0.3, 2000)})
    old.loc[0, "x"] = 5e13
    assert vm.FeatureDrift().run(old + 0.5, old).status == "fail"
    assert vm.FeatureDrift().run(old, old).status == "pass"


# ---- long whole numbers ----


@pytest.mark.parametrize("base", [0, 2**53, LONG, 2**63, -LONG])
def test_errors_of_long_whole_numbers(base):
    """Every row is wrong by one."""
    odd = np.arange(1000) % 2
    y, p = (np.array([base + int(k) for k in side]) for side in (odd, 1 - odd))
    data = amounts(y, p)
    for ref in (None, amounts(y, y)):
        res = vm.RegressionQuality().expect("rmse", vm.lt(0.1)).run(data, ref)
        assert res.status == "fail" and res.metrics["rmse"] == res.metrics["max_error"] == 1
    assert vm.RegressionErrors().run(amounts(y, y + y.dtype.type(1))).metrics["bias"] == 1
    if base:
        assert res.metrics["mape"] == pytest.approx(1 / abs(base))


@pytest.mark.parametrize("form", ["Int64", object, str])
def test_long_amounts_with_gaps_or_as_text(form):
    y = pd.Series(LONG + np.arange(300))
    p = (y + 1).astype(form)
    y = y.astype(form)
    y[3], p[5] = (None, None) if form is str else (pd.NA, pd.NA)
    res = vm.RegressionQuality().run(amounts(y, p))
    assert res.metrics["rmse"] == res.metrics["bias"] == 1
    assert res.metrics["evaluated_rows"] == 298


def test_your_functions_get_long_amounts_as_they_are():
    y, seen = LONG + np.arange(300), []

    def off(true, said, *_):
        seen.append((int(true.min()) >= LONG, {*(said.astype(object) - true.astype(object))}))
        return np.abs(said - true).astype(float)

    data = amounts(y, y + 1, when=pd.date_range("2026-01-01", periods=300))
    data.datetime = "when"
    res = vm.RegressionQuality({"mine": lambda t, p: off(t, p).max()}).run(data)
    assert res.metrics["mine"] == 1
    assert vm.QualityOverTime(cost=off).run(data).metrics["first_period"] == 1

    class Model:
        def __init__(self, by):
            self.by = by

        def predict(self, X):
            return LONG + X["x"].to_numpy() + self.by

    models = {"exact": Model(0), "off": Model(1)}
    for scorer in (None, lambda t, p: -off(t, p).max()):
        res = vm.ModelComparison(models, scorer, rounds=20).run(data)
        assert res.metrics["score.exact"] == 0 and abs(res.metrics["score.off"]) == 1
    assert all(as_they_are and by in ({0}, {1}) for as_they_are, by in seen)


def test_a_report_shows_long_amounts_and_not_what_is_left_of_them():
    y = LONG + np.arange(300)
    data = amounts(y, y + 1)
    res = vm.RegressionQuality().run(data)
    chart = json.dumps(res.to_dict(), default=str) if hasattr(res, "to_dict") else str(res.blocks)
    assert "1152921504606" in chart
    rows = vm.RegressionErrors().run(data)
    assert str(LONG + 299) in str(rows.blocks)


def test_a_reference_keeps_long_answers(tmp_path):
    y = LONG + np.arange(300)
    path = vm.Reference(amounts(y, y + 1)).save(tmp_path / "ref")
    kept = vm.Reference.load(path).dataset
    assert (kept.df[kept.prediction] - kept.df[kept.label] == 1).all()


def test_what_no_score_can_tell_is_said():
    """From 5 to 2**60, there is no number to count from that keeps all digits."""
    y = np.array([5, LONG + 1] * 100)
    with pytest.warns(UserWarning, match="Errors in their last digits can count as none"):
        vm.RegressionQuality().run(amounts(y, y))
    huge = pd.Series([2**70 + k for k in range(200)], dtype=object)
    with pytest.warns(UserWarning, match="Errors in their last digits can count as none"):
        vm.RegressionQuality().run(amounts(huge, huge))


@pytest.mark.parametrize("base", [2**53, LONG, 2**63, -LONG])
def test_statistics_of_long_whole_numbers(base):
    df = pd.DataFrame({"id": np.array([base, base + 1] * 100)})
    found = vm.ColumnProfile().run(df).metrics
    assert (found["min.id"], found["max.id"]) == (base, base + 1)
    assert found["unique.id"] == 2 and found["std.id"] == pytest.approx(0.5, abs=0.01)
    now = df + df["id"].dtype.type(1)
    res = vm.StatisticsChange().run(now, df)
    assert res.metrics["mean_shift.id"] == pytest.approx(2, abs=0.01)
    assert vm.FeatureDrift().run(now, df).status == "fail"
    many = pd.DataFrame({"id": np.array([base + k for k in range(200)])})
    assert vm.OutOfRange().run(many + many["id"].dtype.type(5), many).metrics["outside_values"] == 5


@pytest.mark.parametrize("dtype", ["int64", "Int64", str])
def test_a_long_id_that_gives_the_label_away(dtype):
    rng = np.random.default_rng(42)
    ids = rng.permutation(120)
    df = pd.DataFrame({"x": rng.normal(size=120), "y": (ids >= 60).astype(int)})
    powers = []
    for base in (0, LONG):
        df["id"] = pd.Series(base + ids).astype(dtype)
        data = vm.Dataset(df, "y", index="id", task="classification")
        res = vm.IdentifierLeakage().run(data)
        assert res.status == "fail"
        powers.append(res.metrics["max_id_power"])
    assert powers[0] == pytest.approx(powers[1])
    feature = vm.Dataset(df.assign(id=LONG + ids), "y", task="classification")
    assert vm.LabelLeakage().run(feature).status == "fail"


def test_a_full_report_on_long_numbers(tmp_path):
    rng = np.random.default_rng(0)

    def side(start):
        y = LONG + rng.integers(0, 1000, 400)
        when = pd.Timestamp("2026-03-08").value + np.arange(400) * 10**9 + start
        df = pd.DataFrame({"a": rng.normal(size=400), "b": y - 3, "y": y, "p": y + 1, "at": when})
        return vm.Dataset(df, "y", prediction="p", datetime="at", task="regression")

    rep = vm.full_suite().run(side(10**12), side(0))
    assert rep.counts["error"] == 0, rep
    assert rep["RegressionQuality"].metrics["rmse"] == 1
    rep.save_html(tmp_path / "r.html")
    rep.to_json(tmp_path / "r.json")
