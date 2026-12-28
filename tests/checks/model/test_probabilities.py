"""Calibration, gains, and probabilities that are missing."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

import validmetrics as vm
from samples import ds, frame, with_scores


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
