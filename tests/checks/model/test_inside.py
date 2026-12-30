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


class Answers:
    """A model that is one function."""

    def __init__(self, predict):
        self.predict = predict


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_importance_counts_the_rows_with_an_answer(task):
    """It is that of the data without the others."""
    df = frame(800)
    amounts = task == "regression"

    def predict(X):
        score = X["a"] + X["b"] / 2
        known = score if amounts else np.where(score > 0, "yes", "no")
        return np.where(X["g"] == "x", np.nan if amounts else None, known)

    def importance(rows):
        data = ds(rows.assign(y=rows["a"]) if amounts else rows, task=task)
        return vm.FeatureImportance().run(data, model=Answers(predict))

    some, all_known = importance(df), importance(df[df["g"] != "x"])
    assert some.metrics == all_known.metrics and some.metrics["top_importance"] > 0.1
    gaps = (df["g"] == "x").sum()
    assert some.summary == f"{all_known.summary} {gaps} rows have no prediction and don't count."


def test_a_model_that_always_says_the_same_leans_on_nothing():
    data = ds(frame(300), features=["a", "b"])
    res = vm.FeatureImportance().run(data, model=Answers(lambda X: np.full(len(X), "no")))
    assert res.metrics["unused_features"] == 2
    assert res.summary == "No feature had a measurable effect."


@pytest.mark.parametrize("power", [-900, 0, 900])
def test_a_feature_counts_in_any_unit(power):
    df = frame(300)[["a", "b"]] * 2.0**power
    data = ds(df.assign(y=2 * df["a"]), task="regression")
    res = vm.FeatureImportance().run(data, model=Answers(lambda X: 2 * X["a"]))
    assert res.metrics["unused_features"] == 1 and "leans most on a" in res.summary


@pytest.mark.parametrize("when", ["never", "in order"])
def test_importance_needs_answers(when):
    df = frame(300).sort_values("a", ignore_index=True)

    def predict(X):
        there = when != "never" and X["a"].is_monotonic_increasing
        return np.where(X["a"] > 0, "yes", "no") if there else np.full(len(X), None)

    res = vm.FeatureImportance().run(ds(df), model=Answers(predict))
    assert res.status == "skip" and res.summary.startswith("The model has no prediction ")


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


class Rounds:
    """A boosted model of ``a``, as its answers after each round."""

    def __init__(self, *rounds):
        self.rounds = rounds

    def staged_predict(self, X):
        return [np.full(len(X), v) if isinstance(v, float) else v(X["a"]) for v in self.rounds]

    def predict(self, X):
        return self.staged_predict(X)[-1]


@pytest.mark.parametrize("gone", [np.nan, np.inf, 1e200])
def test_a_model_that_learns_until_its_numbers_explode(gone):
    df = frame(300)
    sides = [ds(df.assign(y=df["a"]), task="regression")] * 2

    def learned(*rounds):
        return vm.TrainingCurve().run(*sides, model=Rounds(*rounds))

    better, good = (lambda a: a * 0.5), (lambda a: a * 0.9)
    assert learned(better, good).status == "pass"
    assert learned(gone, better, good).status == "pass"
    res = learned(better, good, gone)
    assert res.status == "warn" and res.metrics["best_rounds"] == 2
    if gone == 1e200:  # that is a number, although a float has no room for its square
        assert res.summary.endswith("at an RMSE of 0.102. In the end, it is 1e+200.")
        return
    assert res.metrics["decline"] is None
    assert (
        res.summary == "Quality peaks at 2 of 3 rounds. In the end, some rows have no prediction."
    )
    assert [x for x, _ in res.blocks[0]["series"][0]["points"]] == [1, 2]
    assert learned(gone, gone).status == "skip"


@pytest.mark.parametrize("steps", [1, 2, 20])
def test_a_model_that_was_perfect_once(steps):
    """No percentage tells how much worse than 0 an RMSE is. That is no reason to pass."""
    side = ds(frame(300).assign(y=lambda d: d["a"]), task="regression")
    exact, off, noise = (lambda a: a), (lambda a: a + 100), (lambda a: a * (1 + 2e-16))

    def learned(*rounds):
        return vm.TrainingCurve(steps).run(side, side, model=Rounds(*rounds))

    res = learned(exact, off)
    assert res.status == "warn" and res.metrics["decline"] is None
    assert res.conditions[0].why == "no percentage tells how much worse than perfect it got"
    assert res.summary == "Quality peaks at 1 of 2 rounds, at an RMSE of 0. In the end, it is 100."
    for good in ((exact, exact), (off, exact), (exact, noise), (noise, exact)):
        assert learned(*good).status == "pass", good


@pytest.mark.parametrize("steps", [1, 2, 3, 7, 50])
def test_the_curve_ends_with_the_model_as_it_is(steps):
    side = ds(frame(300).assign(y=lambda d: d["a"]), task="regression")
    rounds = [lambda a, k=k: a * 0.8**k for k in range(30, 0, -1)] + [lambda a: a * 3]
    model = Rounds(*rounds)
    res = vm.TrainingCurve(steps).run(side, side, model=model)
    points = res.blocks[0]["series"][0]["points"]
    assert points[0][0] == 1 and points[-1][0] == res.metrics["rounds"] == 31
    assert points[-1][1] == vm.RegressionQuality().run(side, model=model).metrics["rmse"]
    assert res.status == "warn" and len(points) == max(2, min(steps, 31))


def test_answers_after_each_round_are_read_like_any_other():
    """In a list, numpy would make the text 'nan' of a gap, and count it as one more class."""
    side = ds(frame(300))
    some = Rounds(lambda a: ["yes"] * len(a), lambda a: ["yes"] * (len(a) - 1) + [np.nan])
    res = vm.TrainingCurve().run(side, side, model=some)
    assert res.status == "warn" and res.summary.endswith(
        "In the end, some rows have no prediction."
    )
    short = Rounds(lambda a: ["yes"] * len(a), lambda a: ["yes"] * 7)
    res = vm.TrainingCurve().run(side, side, model=short)
    assert res.status == "error" and "predict returned 7 values for 300 rows" in res.summary


class Rated(Rounds):
    """The same with probabilities of "no" and "yes"."""

    classes_ = ["no", "yes"]

    def staged_predict_proba(self, X):
        return [np.column_stack([1 - p, p]) for p in Rounds.staged_predict(self, X)]

    def staged_predict(self, X):
        return [np.where(p[:, 1] >= 0.5, "yes", "no") for p in self.staged_predict_proba(X)]

    def predict_proba(self, X):
        return self.staged_predict_proba(X)[-1]


def test_the_curve_goes_by_your_threshold():
    """What is best at 0.5 can be bad for the decisions that you really make."""
    side = ds(frame(600))
    good, shy = (lambda a: 1 / (1 + np.exp(-3 * a))), (lambda a: 0.4 / (1 + np.exp(-3 * a)))
    model = Rated(good, shy)
    for threshold, status in ((None, "warn"), (0.2, "pass")):
        res = vm.TrainingCurve().run(side, side, model=model, threshold=threshold)
        quality = vm.ClassificationQuality().run(side, model=model, threshold=threshold)
        assert res.status == status, res
        assert res.blocks[0]["series"][0]["points"][-1] == [2, quality.metrics["f1"]]
    only_classes = Rounds(lambda a: np.where(a > 0, "yes", "no"))
    only_classes.classes_, only_classes.predict_proba = ["no", "yes"], model.predict_proba
    res = vm.TrainingCurve().run(side, side, model=only_classes, threshold=0.2)
    assert res.status == "skip" and "staged_predict_proba" in res.summary


def test_early_stopping_with_xgboost():
    """It keeps the trees of the last rounds, but doesn't use them for an answer."""

    class Booster:
        num_boosted_rounds = staticmethod(lambda: 9)

    class Stopped:
        __module__, best_iteration = "xgboost.sklearn", 4
        get_booster = staticmethod(Booster)

        def predict(self, X, iteration_range=(0, 5)):
            return X["a"] * iteration_range[1] / 5

    side = ds(frame(300).assign(y=lambda d: d["a"]), task="regression")
    res = vm.TrainingCurve().run(side, side, model=Stopped())
    assert res.status == "pass" and res.metrics["rounds"] == res.metrics["best_rounds"] == 5
    del Stopped.best_iteration
    res = vm.TrainingCurve().run(side, side, model=Stopped())
    assert res.status == "warn" and res.metrics["rounds"] == 9


def test_early_stopping_with_the_real_xgboost():
    xgboost = pytest.importorskip("xgboost")
    train, test, check = (frame(400, seed) for seed in range(3))
    model = xgboost.XGBClassifier(n_estimators=300, early_stopping_rounds=20)
    x, codes = ["a", "b"], {"no": 0, "yes": 1}
    model.fit(train[x], train["y"].map(codes), eval_set=[(check[x], check["y"].map(codes))])
    sides = [ds(df.assign(y=df["y"].map(codes)), features=x) for df in (test, train)]
    res = vm.TrainingCurve().run(*sides, model=model)
    assert res.metrics["rounds"] == model.best_iteration + 1 < 300
    f1 = vm.ClassificationQuality().run(*sides, model=model).metrics["f1"]
    assert res.blocks[0]["series"][0]["points"][-1][1] == pytest.approx(f1)


def test_what_lightgbm_train_gives():
    """The booster itself, without the shell that looks like a model of scikit-learn."""
    lightgbm = pytest.importorskip("lightgbm")
    train, test = (frame(400, seed).assign(y=lambda d: d["a"] * 3) for seed in range(2))
    learn, x = {"verbose": -1, "num_threads": 1}, ["a", "b"]
    model = lightgbm.train(learn, lightgbm.Dataset(train[x], train["y"]), 30)
    sides = [ds(df, features=x, task="regression") for df in (test, train)]
    res = vm.TrainingCurve().run(*sides, model=model)
    assert res.metrics["rounds"] == 30 and res.status != "error"


def test_rounds_of_a_model_that_answers_in_a_column():
    """As CatBoost does with more than two classes."""

    def said(a):
        return np.where(a > 0, "yes", "no").reshape(-1, 1)

    res = vm.TrainingCurve().run(ds(frame(300)), ds(frame(300, seed=1)), model=Rounds(said, said))
    assert res.status == "pass" and res.metrics["decline"] == 0, res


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


@pytest.mark.parametrize("offset", [0.0, 1e12, -1e12])
def test_training_decline_is_independent_of_target_offset(offset):
    x = offset + np.arange(100)
    side = ds(pd.DataFrame({"a": x, "y": x}), task="regression")
    model = Rounds(lambda a: a + 0.125, lambda a: a + 0.5)
    result = vm.TrainingCurve().run(side, side, model=model)
    assert result.status == "warn"
    assert result.metrics["decline"] == pytest.approx(3)
    assert result.data["curves"]["current"][-1][1] == pytest.approx(0.5)
