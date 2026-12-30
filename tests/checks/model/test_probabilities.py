"""Calibration, gains, and probabilities that are missing."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

import validmetrics as vm
from samples import block, ds, frame, with_scores
from validmetrics.checks.model.probabilities import _shortest


def test_gains():
    df = pd.DataFrame({"x": range(1000), "y": ["yes"] * 100 + ["no"] * 900})
    perfect = vm.GainsCurve().run(ds(df.assign(p=1 - df["x"] / 1000), proba="p"), positive="yes")
    assert perfect.metrics["lift_at_10"] == pytest.approx(10)
    assert perfect.metrics["separation"] == pytest.approx(1)
    # Equal scores carry no information, whatever the order of the rows.
    blind = vm.GainsCurve().run(ds(df.assign(p=0.5), proba="p"), positive="yes")
    assert blind.metrics["lift_at_10"] == pytest.approx(1)


def test_calibration_allows_for_chance():
    rng = np.random.default_rng(0)
    p = rng.random(250)
    y = np.where(rng.random(250) < p, "yes", "no")
    df = pd.DataFrame({"x": range(250), "y": y, "p": p})
    fair = vm.Calibration().run(ds(df, proba="p"))
    assert fair.status == "pass" and fair.metrics["calibration_error"] > 0.03
    too_sure = df.assign(p=(p > 0.5) * 0.98 + 0.01)
    assert vm.Calibration().run(ds(too_sure, proba="p")).status == "warn"


def rated_right(n, seed):
    """Rows that have the class yes exactly as often as their probability says."""
    rng = np.random.default_rng(seed)
    p = rng.random(n)
    y = np.where(rng.random(n) < p, "yes", "no")
    return ds(pd.DataFrame({"x": range(n), "y": y, "p": p}), proba="p", task="classification")


def test_calibration_of_a_small_batch():
    """In a few rows, chance alone makes a large gap. So a gap says little there, and none does
    too."""
    results = [vm.Calibration().run(rated_right(20, seed), positive="yes") for seed in range(50)]
    assert sum(res.status == "warn" for res in results) <= 2
    few = next(res for res in results if res.status == "pass")
    assert few.weak in few.summary and few.weak.startswith("With 20 rows, only a gap above ")
    assert few.weak.endswith(" would stand out from chance. A smaller one can go unnoticed.")
    many = vm.Calibration().run(rated_right(2000, 0))
    assert many.status == "pass" and not many.weak
    assert many.summary.startswith("The predicted probability of yes is off by ")


@pytest.mark.parametrize("positive", ["a", "b"])
def test_a_class_that_a_model_of_two_never_learned(positive):
    """The model is always sure of a. What it says about b is right, because there is none. But
    half of the rows are c."""
    df = pd.DataFrame({"x": range(200), "y": ["a"] * 100 + ["c"] * 100, "pa": 1.0, "pb": 0.0})
    settings = dict(proba={"a": "pa", "b": "pb"}, features=["x"])
    res = vm.Calibration().run(ds(df, **settings), positive=positive)
    assert res.status == "warn" and res.metrics["calibration_error"] == 0.5
    assert res.metrics["brier"] == (0.5 if positive == "a" else 0.0)
    assert res.summary == (
        "The predicted probability of a is off by 50% on average. Chance alone would give 0%. "
        "100 rows have a label that the model never learned (c)."
    )
    known = vm.Calibration().run(ds(df[:100], **settings), positive=positive)
    assert known.status == "pass" and "never learned" not in known.summary
    assert known.summary.startswith(f"The predicted probability of {positive} is off by 0%")
    three = df.assign(pc=0.0).assign(y=["a"] * 100 + ["d"] * 100)
    three = ds(three, proba={"a": "pa", "b": "pb", "c": "pc"}, features=["x"])
    assert vm.Calibration().run(three).summary == (
        "The confidence in the top class is off by 50% on average. Chance alone would give 0%. "
        "100 rows have a label that the model never learned (d)."
    )


def three_classes(y, p, order="abc"):
    """The same rows and probabilities, with the classes under other names."""
    df = pd.DataFrame({"x": 1.5, "y": [order["abc".index(c)] for c in y]}, index=range(len(y)))
    df[[f"p{c}" for c in order]] = p
    return ds(df, proba={c: f"p{c}" for c in "abc"}, features=["x"])


def test_rows_without_a_most_likely_class_have_no_calibration():
    """To take the first class made 0% or 32% of the same probabilities, by the name of each."""
    y, equal = ["a"] * 100 + ["b"] * 195 + ["c"] * 5, np.full((300, 3), 1 / 3)
    for order in ("abc", "bac", "cba"):
        res = vm.Calibration().run(three_classes(y, equal, order))
        assert res.status == "info" and res.metrics["brier"] == pytest.approx(2 / 3)
        assert res.metrics["calibration_error"] is res.metrics["excess_gap"] is None
        assert (res.metrics["decided_share"], res.metrics["undecided_rows"]) == (0, 300)
        assert "In 300 rows, every class has the same probability" in res.summary
    data = three_classes(y, equal)
    yours = vm.Calibration().expect("excess_gap", vm.lt(0.1)).run(data)
    assert "no row has a most likely class" in yours.summary
    assert vm.Calibration().expect("brier", vm.lt(0.5)).run(data).status == "fail"


@pytest.mark.parametrize("undecided, status", [(10, "pass"), (60, "warn")])
def test_calibration_of_the_rows_that_have_a_most_likely_class(undecided, status):
    rng = np.random.default_rng(0)
    p = rng.dirichlet([1, 1, 1], 1000)
    y = np.array(["abc"[rng.choice(3, p=row)] for row in p])
    others = vm.Calibration().run(three_classes(y[undecided:], p[undecided:]))
    assert others.status == "pass" and others.metrics["undecided_rows"] == 0
    p[:undecided] = 1 / 3
    res = vm.Calibration().run(three_classes(y, p))
    for name in ("calibration_error", "chance_gap", "excess_gap"):
        assert res.metrics[name] == others.metrics[name]
    assert res.status == status and res.metrics["undecided_rows"] == undecided
    assert res.metrics["decided_share"] == 1 - undecided / 1000
    allowed = vm.Calibration().expect("decided_share", vm.gte(0.9)).run(three_classes(y, p))
    assert allowed.status == "pass"


def test_classes_that_share_the_first_place_count_alike():
    rng = np.random.default_rng(1)
    p = np.array([[0.4, 0.4, 0.2], [0.2, 0.4, 0.4], [0.6, 0.2, 0.2]])[rng.integers(3, size=600)]
    y = np.array(["abc"[rng.choice(3, p=row)] for row in p])
    fair, off = [], []
    for order in ("abc", "bca", "cab", "cba"):
        fair.append(vm.Calibration().run(three_classes(y, p, order)))
        off.append(vm.Calibration().run(three_classes(["c"] * 600, p, order)))
    assert {res.status for res in fair} == {"pass"} and {res.status for res in off} == {"warn"}
    for each in (fair, off):
        gaps = [res.metrics["calibration_error"] for res in each]
        assert gaps == pytest.approx([gaps[0]] * 4, abs=1e-12)
        assert len({res.metrics["chance_gap"] for res in each}) == 1


@pytest.mark.parametrize("only", [0, 1])
def test_rows_of_one_class_say_nothing_about_a_threshold(only):
    """Such as a day without any fraud."""
    df = with_scores()
    one = ds(df[df["y"] == only], features=["x"], proba="p")
    for check in (vm.ThresholdExplorer(), vm.GainsCurve()):
        res = check.run(one, ds(df, features=["x"], proba="p"))
        assert res.status == "skip" and res.summary == "Needs rows of both classes"


def test_probabilities_that_are_all_missing():
    df = frame(300).assign(p=lambda d: d["y"], q=np.nan)
    kw = dict(features=["a", "b"], prediction="p")
    res = vm.ClassificationQuality().run(ds(df, proba="q", **kw))
    assert res.summary == "F1 is 1.000. No row has a probability, so there is no ROC AUC."
    limit = vm.ClassificationQuality().expect("roc_auc", vm.gte(0.8))
    assert "because no row has a probability" in limit.run(ds(df, proba="q", **kw)).summary
    assert "probability" not in vm.ClassificationQuality().run(ds(df, **kw)).summary


def test_exact_threshold_between_grid_points():
    df = pd.DataFrame({"x": range(100), "y": [0, 1] * 50, "p": [0.501, 0.502] * 50})
    r = vm.ThresholdExplorer().run(ds(df, proba="p"), threshold=0.5015)
    assert r.metrics["best_f1"] == 1 and r.metrics["best_f1_threshold"] == 0.502
    curve = {row[0]: row[1:] for row in r.blocks[0]["curve"]}
    assert curve[0.5015] == curve[0.502] == [50, 0, 0, 50]


def yes_or_no(y, p):
    df = pd.DataFrame({"x": range(len(y)), "y": y, "p": p})
    return ds(df, proba="p", task="classification")


def test_threshold_survives_export():
    p = [0.50000000001, 0.50000000002] * 50
    r = vm.Suite("Cutoff", [vm.ThresholdExplorer()]).run(yes_or_no([0, 1] * 50, p))
    cutoff = r.to_dict()["checks"][0]["metrics"]["best_f1_threshold"]
    assert f1_score([0, 1] * 50, np.array(p) >= cutoff) == 1


def test_single_class_loss():
    r = vm.ClassificationQuality().run(
        yes_or_no([1] * 100, [0.01] * 100), yes_or_no([0, 1] * 50, [0.01, 0.99] * 50)
    )
    assert r.metrics["log_loss"] == pytest.approx(-np.log(0.01))
    assert r.metrics["roc_auc"] is None and r.metrics["average_precision"] is None


def test_the_best_threshold_is_short_and_picks_the_same_rows():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(rng.normal(0.4 + 0.2 * y, 0.15), 0, 1)
    res = vm.ThresholdExplorer().run(yes_or_no(y, p))
    best, every = res.metrics["best_f1_threshold"], [f1_score(y, p >= t) for t in np.unique(p)]
    assert f1_score(y, p >= best) == pytest.approx(max(every)) == res.metrics["best_f1"]
    assert len(str(best)) <= 6 and f"peaks at a threshold of {best}." in res.summary
    for low, high, short in (
        (0.31, 0.5, 0.5),
        (0.31, 0.4999, 0.4),
        (-1, 0.3, 0.0),
        (0.2, 0.2001, 0.2001),
    ):
        assert _shortest(low, high) == short


@pytest.mark.parametrize("positive,expected", [("A", 0.136), ("B", 0.16)])
def test_brier_follows_positive_class_even_when_the_other_gap_is_worse(positive, expected):
    class Model:
        classes_ = np.array(["A", "B"])

        def predict(self, X):
            return np.repeat("B", len(X))

        def predict_proba(self, X):
            return np.tile([0.2, 0.8], (len(X), 1))

    labels = ["A"] * 320 + ["B"] * 1600 + ["C"] * 80
    data = ds(pd.DataFrame({"x": range(len(labels)), "y": labels}), task="classification")
    check = vm.Calibration().expect("brier", vm.lt(0.15))
    result = check.run(data, model=Model(), positive=positive)
    assert result.metrics["brier"] == pytest.approx(expected)
    assert result.metrics["calibration_error"] == pytest.approx(0.04)
    assert result.status == ("fail" if expected > 0.15 else "pass")


def by_shop(off=0.0, n=4000, seed=0):
    """Right on average. In shop u the model says too little, and in shop v too much."""
    rng = np.random.default_rng(seed)
    p, shop = rng.uniform(0.3, 0.7, n), rng.choice(["u", "v"], n)
    real = p + np.where(shop == "u", off, -off)
    y = (rng.random(n) < real).astype(int)
    return ds(pd.DataFrame({"x": rng.random(n), "shop": shop, "p": p, "y": y}), proba="p")


def test_groups_whose_probabilities_are_off():
    res = vm.Calibration().run(by_shop(0.2))
    assert res.status == "warn" and res.metrics["excess_gap"] < 0.05
    assert res.metrics["group_gap"] > 0.15
    assert "Where shop is" in res.summary
    low, high = block(res, "Groups where")["items"]
    assert low["name"] == "Too low" and low["blocks"][0]["items"][0]["label"] == "shop is u"
    assert high["name"] == "Too high" and high["blocks"][0]["items"][0]["label"] == "shop is v"
    found = [vm.Calibration().run(by_shop(seed=s)).status for s in range(20)]
    assert found.count("warn") <= 1


def test_few_rows_that_all_came_true_prove_little():
    """90% said and 100% came true is what a good model often gets for some rows."""
    df = frame(400)
    df["p"] = np.where(df["y"] == "yes", 0.9, 0.1)
    res = vm.Calibration().run(ds(df, proba="p", features=["a", "b"]))
    assert res.metrics["excess_group_gap"] < 0.05 < res.metrics["group_gap"]


def test_gains_by_tenth():
    df = with_scores()
    res = vm.GainsCurve().run(ds(df, proba="p", features=["x"]))
    bars = [i["value"] for i in block(res, "Share that is 1")["items"]]
    assert len(bars) == 10 and bars[0] > 0.85 and bars[-1] < 0.15
    assert np.mean(bars) == pytest.approx(df["y"].mean())
    same = vm.GainsCurve().run(ds(df.assign(p=0.5), proba="p", features=["x"]))
    flat = [i["value"] for i in block(same, "Share that is 1")["items"]]
    assert flat == pytest.approx([df["y"].mean()] * 10)
