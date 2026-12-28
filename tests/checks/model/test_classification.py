"""Scores and confusion of classes."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import (
    RandomForestClassifier,
)

import validmetrics as vm
from samples import ds, frame01, told


def test_multiclass(model):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(900, 3)), columns=list("abc"))
    y = np.array(["r", "g", "b"])[X.to_numpy().argmax(axis=1)]
    m = RandomForestClassifier(30, random_state=0).fit(X[:600], y[:600])
    d = X.assign(y=y)
    rep = vm.performance_suite().run(vm.Dataset(d[600:], "y"), vm.Dataset(d[:600], "y"), model=m)
    assert rep.counts["error"] == 0, rep["ClassificationQuality"].detail
    assert "ThresholdExplorer" not in rep.to_frame()["check"].tolist()
    _, scores, _, tabs, _ = rep["ClassificationQuality"].blocks
    assert [chart["title"] for chart in scores["items"]] == ["F1", "Precision", "Recall"]
    f1 = [item["value"] for item in scores["items"][0]["items"]]
    assert f1 == sorted(f1) and len(f1) == 3  # the weakest class first, in every chart
    assert len({tuple(i["label"] for i in chart["items"]) for chart in scores["items"]}) == 1
    for view in tabs["items"]:  # two curves, and the probability of this class
        curves, spread = view["blocks"]
        assert [c["title"] for c in curves["items"]] == ["ROC curve", "Precision-recall curve"]
        assert spread["data"]["names"] == [view["name"], "Other classes"]


def test_confusion_has_every_class_that_occurs(model):
    df = frame01(600)
    df.loc[:49, "y"] = 2  # one that the model never learned
    res = vm.ConfusionMatrix().run(ds(df), model=model)
    grid = res.blocks[0]["items"][0]
    assert grid["rows"] == ["0", "1", "2"] and np.sum(grid["labels"]) == 600
    assert res.metrics["worst_recall"] == 0


def test_confusion_of_both_datasets(model):
    cur, ref = ds(frame01(seed=1), name="May"), ds(frame01(seed=2), name="April")
    (both,) = vm.ConfusionMatrix().run(cur, ref, model=model).blocks
    assert [grid["title"] for grid in both["items"]] == ["May", "April"]
    assert np.allclose(np.sum(both["items"][1]["values"], axis=1), 1)
    (alone,) = vm.ConfusionMatrix().run(cur, model=model).blocks
    assert len(alone["items"]) == 1


def test_a_rare_class_in_a_small_batch():
    """None of six is found. With so few, that can happen to a model that finds one in four."""
    row = np.arange(6000)
    before = pd.DataFrame({"x": 0.0, "y": row % 50 == 0, "p": row % 200 == 0}).astype(int)
    now = pd.DataFrame({"x": 0, "y": [1] * 6 + [0] * 294, "p": 0})
    many = pd.concat([now] * 10, ignore_index=True)  # none of sixty is no chance
    for batch, status in ((now, "pass"), (many, "fail")):
        res = vm.ClassificationQuality().run(ds(batch, prediction="p"), ds(before, prediction="p"))
        assert res.metrics["reference_f1"] - res.metrics["f1"] > 0.15 and res.status == status


def test_a_pass_with_too_few_rows_of_a_class_says_so():
    """The rare class can get much worse without anyone noticing."""
    rng = np.random.default_rng(0)

    def scored(n, churn):
        y = np.where(np.arange(n) < churn, "churn", "stay")
        wrong = rng.random(n) < np.where(y == "churn", 0.4, 0.05)
        flipped = np.where(y == "churn", "stay", "churn")
        return ds(
            pd.DataFrame({"x": range(n), "y": y, "p": np.where(wrong, flipped, y)}), prediction="p"
        )

    ref = scored(20_000, 4000)
    few, many = (
        vm.ClassificationQuality().run(scored(*size), ref) for size in ((400, 20), (9000, 2000))
    )
    assert few.status == many.status == "pass" and not many.weak
    assert few.weak in few.summary and few.weak.startswith(
        "With 20 rows of churn, only F1 (macro) below"
    )
    rows = few.blocks[2]
    assert {i["label"]: i["value"] for i in rows["items"]} == {"churn": 20, "stay": 380}
    report = vm.Suite("Scores", [vm.ClassificationQuality()]).run(scored(400, 20), ref)
    assert "Passed on too few rows to say much: Prediction quality" in repr(report)
    assert report.to_dict()["checks"][0]["weak"]
    said = told(report._payload()["story"])
    assert (
        said == "Prediction quality passed, but on too few rows to rule out a change that matters."
    )


def test_rare_prediction_kept_in_matrix():
    y = [str(i) for i in range(15) for _ in range(20)] + ["15"]
    df = pd.DataFrame({"x": range(len(y)), "y": y, "p": ["15"] * 20 + y[20:]})
    r = vm.ConfusionMatrix().run(vm.Dataset(df, label="y", prediction="p"))
    matrix = r.blocks[0]["items"][0]
    assert matrix["labels"][matrix["rows"].index("0")][-1] == 20
    assert all(sum(row) == 1 for row in matrix["values"])


def test_scorers_need_a_name_of_their_own():
    for name in ("f1", "f1.yes", "reference_accuracy", "noise.f1", "roc_auc.yes"):
        with pytest.raises(ValueError, match="Reserved"):
            vm.ClassificationQuality({name: lambda *_: 1})
    with pytest.raises(ValueError, match="Reserved"):
        vm.RegressionQuality({"rmse": lambda *_: 0})
