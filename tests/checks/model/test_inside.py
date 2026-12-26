"""What a model relies on, how it learned, and how fast it is."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

import validmetrics as vm
from samples import ds, frame


def test_importance_of_repeated_features():
    df = frame(2000)
    df["a_copy"] = df["a"]
    num = ["a", "b", "a_copy"]
    df["noise"] = np.random.default_rng(1).normal(size=len(df))
    model = LogisticRegression().fit(df[[*num, "noise"]], df["y"])
    m = vm.FeatureImportance().run(ds(df, features=[*num, "noise"]), model=model)
    assert "together with a_copy" in m.features["a"][0][0]
    assert m.features["noise"][0][0] == "No measurable effect on the model"
    assert m.metrics["unused_features"] == 1


@pytest.mark.parametrize("kind", ["sklearn", "hist", "xgboost", "lightgbm"])
def test_training_curve(kind):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 5)), columns=list("abcde"))
    y = pd.Series((X["a"] + rng.normal(0, 1.5, 600) > 0).astype(int))
    if kind == "sklearn":
        model = GradientBoostingClassifier(n_estimators=250, max_depth=4, random_state=0)
    elif kind == "hist":
        y = X["a"] + rng.normal(0, 1.5, 600)
        model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.3, random_state=0)
    elif kind == "xgboost":
        model = pytest.importorskip(kind).XGBClassifier(n_estimators=150)
    else:
        model = pytest.importorskip(kind).LGBMClassifier(n_estimators=150, verbose=-1)
    model.fit(X[:300], y[:300])
    d = X.assign(y=y)
    res = vm.TrainingCurve(steps=10).run(ds(d[300:]), ds(d[:300]), model=model)
    assert res.status in ("pass", "warn"), res.detail
    assert res.metrics["rounds"] in (150, 250)
    assert res.metrics["best_rounds"] <= res.metrics["rounds"]
    if kind == "hist":
        assert res.status == "warn"
    in_one_step = vm.TrainingCurve().run(ds(d[300:]), ds(d[:300]), model=LinearRegression())
    assert in_one_step.status == "n/a"


def test_speed_settings_and_map():
    df = frame(600)
    model = LogisticRegression(max_iter=77).fit(df[["a", "b"]], df["y"])
    data = ds(df, features=["a", "b"])
    speed = vm.PredictionSpeed(rows=100, single_calls=3).run(data, model=model)
    assert speed.metrics["single_ms"] > 0
    info = vm.ModelInfo().run(data, model=model).blocks[0]["rows"]
    assert info[0][1:] == ["max_iter", "77", "yes"]
    grid = vm.SegmentHeatmap("a", "b").run(data, model=model)
    assert grid.blocks[0]["row_title"] == "b" and grid.status == "info"
