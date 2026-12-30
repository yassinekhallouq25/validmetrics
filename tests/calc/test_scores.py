"""Scores of a model, next to those of scikit-learn."""

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as M

import validmetrics as vm
from samples import ds, frame01
from validmetrics.calc.scores import (
    Chances,
    Scored,
    brier,
    classification_scores,
    f1_noise,
    fast_f1,
    regression_scores,
)


def as_scikit_learn(y, p) -> dict:
    """The averages that it gives without being told the classes."""
    y, p, kw = y.astype(str), p.astype(str), dict(average="macro", zero_division=0)
    return {
        "f1": M.f1_score(y, p, **kw),
        "precision": M.precision_score(y, p, **kw),
        "recall": M.recall_score(y, p, **kw),
        "accuracy": M.accuracy_score(y, p),
    }


def test_scores_count_every_class_that_occurs(model):
    """A class that the model never learned counts as well, and so does one that nobody expected."""
    ref, base = frame01(600, seed=2), frame01(600, seed=1)
    new = np.arange(600) % 20 == 0
    odd = base.assign(p=model.predict(base), q=model.predict_proba(base)[:, 1])
    odd["r"] = 1 - odd["q"]
    alone, some = base.assign(y=base["y"] * 2), base.assign(y=base["y"].where(~new, 2))
    stored = dict(features=["a", "b"], prediction="p")
    for now, kw, run in (
        (some, {}, dict(model=model)),  # 0, 1 and 2, where the model knows 0 and 1
        (alone, {}, dict(model=model)),  # 0 and 2, so one that it knows is not there
        (odd.assign(y=some["y"]), {**stored, "proba": "q"}, {}),
        (odd.assign(y=some["y"]), {**stored, "proba": {0: "r", 1: "q"}}, {}),
        (odd.assign(p=odd["p"].where(~new, 3)), stored, {}),  # predicted, but never the label
    ):
        said = now["p"] if "p" in now else pd.Series(model.predict(now))
        rep = vm.performance_suite().run(ds(now, **kw), ds(ref), **run)
        assert rep.counts["error"] == 0, rep
        got = rep["ClassificationQuality"]
        for name, value in as_scikit_learn(now["y"], said).items():
            assert got.metrics[name] == pytest.approx(value), name
        if run or "proba" in kw:
            assert f"{(now['y'] == 2).sum()} rows have a label that the model never" in got.summary
            assert got.metrics["recall.2"] == 0 and got.metrics["log_loss"] > 0
        if run:
            same = rep["BaselineComparison"].metrics["model_score"]
            assert same == pytest.approx(got.metrics["f1"])
    known = vm.ClassificationQuality().run(ds(base), ds(some), model=model)  # only on one side
    assert "never learned" not in known.summary and known.metrics["reference_recall.2"] == 0


@pytest.mark.parametrize("wrong", [0, 5])
def test_a_class_without_a_row_has_no_recall(wrong):
    """In a quiet week, nobody commits fraud. That is no reason for an alert about its recall."""
    ref = frame01(600, seed=2).assign(p=lambda d: d["y"])
    now = frame01(300, seed=1).assign(y=0, p=lambda d: (d.index < wrong).astype(int))
    check = vm.ClassificationQuality().without_defaults().expect("recall.1", vm.gte(0.8))
    res = check.expect("f1.1", vm.gte(0.8)).run(*(ds(d, prediction="p") for d in (now, ref)))
    assert res.metrics["recall.1"] is None and res.metrics["f1.1"] is None
    assert res.metrics["precision.1"] == (0 if wrong else None)
    assert res.metrics["reference_recall.1"] == 1 and res.status == "warn"
    assert "Recall of 1 could not be tested, because no row is 1." in res.summary
    assert [i["label"] for i in res.blocks[1]["items"][0]["items"]] == ["0"]


def test_a_prediction_without_a_probability_still_counts():
    """F1 needs a label and a prediction, and ROC AUC a label and a probability."""
    rng, df = np.random.default_rng(0), frame01(1200)
    df["q"] = 1 / (1 + np.exp(-df["a"] - df["b"] + rng.normal(size=1200)))
    df["p"] = (df["q"] > 0.5).astype(int)
    df = df.astype({"y": object, "p": object})
    for c in ("y", "p", "q"):
        df.loc[rng.random(1200) < 0.1, c] = None
    rep = vm.performance_suite().run(ds(df, features=["a", "b"], prediction="p", proba="q"))
    both, sure = (df.dropna(subset=["y", c]) for c in ("p", "q"))
    got, gaps = rep["ClassificationQuality"], rep["MissingPredictions"]
    assert got.metrics["f1"] == pytest.approx(as_scikit_learn(both["y"], both["p"])["f1"])
    auc = M.roc_auc_score(sure["y"].astype(int), sure["q"])
    assert got.metrics["roc_auc"] == pytest.approx(auc)
    assert (gaps.metrics["scored_rows"], gaps.metrics["chances_rows"]) == (len(both), len(sure))
    unsure = df["p"].notna() & df["q"].isna()
    assert gaps.metrics["no_proba_rows"] == unsure.sum() and gaps.status == "fail"
    assert gaps.rows.equals(unsure | df["p"].isna())
    some = int((unsure & df["y"].notna()).sum())
    assert f"{some} rows have no probability and don't count for ROC AUC" in got.summary
    some = int((df["p"].isna() & df["y"].notna()).sum())
    assert f"{some} rows have no prediction and don't count for F1" in got.summary
    # A metric of your own meets no gap.
    own = vm.ClassificationQuality({"brier": lambda y, p, q: M.brier_score_loss(y == "1", q[:, 1])})
    own = own.run(ds(df, features=["a", "b"], prediction="p", proba="q"))
    all3 = df.dropna().astype({"y": int})
    assert own.metrics["brier"] == pytest.approx(M.brier_score_loss(all3["y"], all3["q"]))
    assert own.metrics["f1"] == got.metrics["f1"] and "ROC AUC or your own metrics" in own.summary
    only = df.assign(p=df["p"].astype(float).fillna(0)).drop(columns="y")
    only = vm.MissingPredictions().run(vm.Dataset(only, features=["a"], prediction="p", proba="q"))
    assert only.status == "warn" and only.metrics["missing_rows"] == 0
    # Without a column for the prediction, it comes from the probability.
    derived = vm.MissingPredictions().run(ds(df.drop(columns="p"), features=["a"], proba="q"))
    assert derived.metrics["missing_rows"] == df["q"].isna().sum()
    assert derived.metrics["no_proba_rows"] == 0


@pytest.mark.parametrize("classes", [["a", "b"], ["a", "b", "c"]])
def test_scores_of_probabilities(classes):
    rng, size = np.random.default_rng(0), len(classes)
    proba = rng.dirichlet(np.ones(size), 500)
    y = np.array(classes, dtype=object)[[rng.choice(size, p=p) for p in proba]]
    said = np.array(classes, dtype=object)[proba.argmax(axis=1)]
    hits = np.array(y)[:, None] == np.array(classes)

    def log_loss(y):
        return classification_scores(Scored(y, said, proba), classes, Chances(y, proba))["log_loss"]

    squares = ((proba - hits) ** 2).sum(axis=1).mean()
    assert brier(y, proba, classes) == pytest.approx(squares / 2 if size == 2 else squares)
    if size == 2:
        assert brier(y, proba, classes) == pytest.approx(M.brier_score_loss(y == "b", proba[:, 1]))
    assert log_loss(y) == pytest.approx(M.log_loss(list(y), proba))
    # Every score rests on the same rows. A class that the model never learned had no chance.
    strange = np.where(np.arange(500) % 5 == 0, "new", y)
    known = -np.log((proba * hits).sum(axis=1))
    assert log_loss(strange) == pytest.approx(
        np.where(strange == "new", -np.log(1e-15), known).mean()
    )
    assert brier(strange, proba, classes) > brier(y, proba, classes) or size == 2


def test_large_class_macro_f1():
    y = np.repeat(np.arange(100), 3)
    pred = y.copy()
    pred[::4] = 0
    assert fast_f1(y, pred, 100) == pytest.approx(M.f1_score(y, pred, average="macro"))
    assert f1_noise(y, pred) > 0
    assert f1_noise(y, y) == 0


@pytest.mark.parametrize("power", [-1000, -600, -30, 30, 600, 1000])
def test_errors_in_any_unit(power):
    """The square of 1e-200 is 0 for a float, so an RMSE of that size was 0, which is perfect."""
    rng, unit = np.random.default_rng(0), 2.0**power
    y = rng.normal(size=300)
    p = y + rng.normal(size=300)
    one, other = (regression_scores(Scored(y * k, p * k, None)) for k in (1, unit))
    assert one["rmse"] == pytest.approx(np.sqrt(M.mean_squared_error(y, p)))
    assert one["r2"] == pytest.approx(M.r2_score(y, p))
    no_unit = ("r2", "wape", "mape", "mape_coverage", "mape_excluded_rows")
    assert other == {k: v if k in no_unit else v * unit for k, v in one.items()}
    df = pd.DataFrame({"x": y, "y": y * unit, "p": p * unit})
    data = ds(df, prediction="p", task="regression")
    assert vm.BaselineComparison().run(data, data).metrics["certainty"] < 0.2
