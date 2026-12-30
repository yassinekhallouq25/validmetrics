"""What is predicted: classes or numbers, and which classes there are."""

import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import validmetrics as vm
from samples import ds, frame, frame01


def test_what_is_predicted_is_worked_out_and_shown():
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame({"a": rng.normal(size=n), "count": rng.poisson(3, n)})
    df["price"], df["kind"] = df["a"] * 9.5, np.where(df["a"] > 0, "x", "y")
    df["flag"] = (df["a"] > 0).astype(int)
    df["near"], df["whole"] = df["count"] + rng.normal(0, 0.4, n), df["count"]

    def facts(label, prediction=None, **kw):
        data = vm.Dataset(df, label, features=["a"], prediction=prediction, **kw)
        rep = vm.Suite("Mine", [vm.ColumnProfile()]).run(data)
        return dict(rep._payload()["facts"])["Predicts"], rep.meta["doubts"]

    assert facts("price") == ("price (a number)", [])
    assert facts("kind") == ("kind (2 classes)", []) and facts("flag")[1] == []
    assert facts("count", "near") == ("count (a number)", [])  # decimals settle it
    with pytest.warns(UserWarning, match="count holds .* whole numbers, which are taken as cl"):
        shown, doubts = facts("count", "whole")
    assert shown.endswith("classes)") and 'say task="regression"' in doubts[0]
    assert facts("count", "whole", task="regression") == ("count (a number)", [])
    assert facts("count", "whole", task="classification")[1] == []
    for label, prediction, message in (
        ("kind", "near", "classes such as .* numbers such as"),
        ("flag", "near", 'say task="regression"'),
    ):
        with pytest.raises(ValueError, match=message):
            facts(label, prediction)
    df["p"] = 0.25
    with pytest.raises(ValueError, match="pass it as proba= instead"):
        facts("flag", "p")


def test_a_model_with_an_empty_list_of_classes_predicts_numbers():
    """That is what every CatBoost model that learned a number has."""

    class CatBoostRegressor:
        classes_ = np.array([], dtype=object)

        def predict(self, X):
            return 3 * X["a"].to_numpy() + 0.5

    df, before = (frame01(400, seed=seed) for seed in (1, 2))
    now, old = (ds(d.assign(y=3 * d["a"]), features=["a", "b"]) for d in (df, before))
    rep = vm.release_suite().run(now, old, CatBoostRegressor())
    assert rep.meta["task"] == "regression" and rep.counts["error"] == 0, rep
    assert rep["RegressionQuality"].metrics["bias"] == pytest.approx(0.5)


def test_a_model_of_an_unknown_kind_is_asked():
    """It has nothing but predict, such as a set of rules or a wrapper of your own."""

    class Own:
        def __init__(self, answer):
            self.predict = answer

    df = frame01(400)
    count = df.assign(y=np.random.default_rng(0).poisson(3, 400))

    def judged(data, answer, **kw):
        rep = vm.performance_suite().run(ds(data, features=["a", "b"], **kw), model=Own(answer))
        assert rep.counts["error"] == 0, rep
        return rep

    rules = judged(df, lambda X: (X["a"] + X["b"] > 0).astype(int))
    assert rules["ClassificationQuality"].metrics["f1"] > 0.8
    amounts = judged(count, lambda X: 3 + X["a"] / 10)
    assert amounts.meta["task"] == "regression" and not amounts.meta["doubts"]
    with pytest.warns(UserWarning, match="taken as classes"):
        assert judged(count, lambda X: X["a"].round().clip(0).astype(int)).meta["doubts"]
    for kw in ({}, dict(task="classification")):  # as a neural network with one output does
        with pytest.raises(ValueError, match="such as [01], .* give it a predict_proba method"):
            judged(df, lambda X: 1 / (1 + np.exp(-X["a"])), **kw)
        with pytest.raises(ValueError, match="give it a predict_proba method"):  # or one per class
            judged(df, lambda X: 1 / (1 + np.exp(-X[["a", "b"]].to_numpy())), **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # some versions of scikit-learn warn about such models
        judged(df, lambda X: (X["a"] > 0).astype(int))
    broken = vm.ClassificationQuality().run(ds(df), model=Own(lambda X: X["nothing"]))
    assert broken.status == "error" and "nothing" in broken.summary


@pytest.mark.parametrize("stored", [float, lambda v: v or None, lambda v: Decimal(repr(v))])
def test_amounts_that_a_model_returns_as_objects(stored):
    """Such as the answers of a server, with None where a call failed."""
    df = frame(300).assign(y=lambda d: d["a"].where(d["g"] != "x", 0.0))
    said = [stored(v) for v in df["y"].tolist()]

    class Remote:
        def predict(self, X):
            return np.array(said, dtype=object)

    res = vm.RegressionQuality().run(ds(df), model=Remote())
    assert res.metrics["rmse"] == 0 and res.metrics["missing_predictions"] == said.count(None)


@pytest.mark.parametrize("gap", [np.nan, None, pd.NA])
@pytest.mark.parametrize("task", ["classification", "regression", None])
def test_a_model_without_any_answer(gap, task):
    """It tells nothing about the task, and there is no score to judge it by."""

    class Broken:
        def predict(self, X):
            return np.full(len(X), gap, dtype=object)

    df = frame(300)
    data = ds(df if task == "classification" else df.assign(y=df["b"]), task=task)
    rep = vm.full_suite().run(data, data, model=Broken())
    assert rep.counts["error"] == 0 and rep.meta["task"] == (task or "regression")
    assert rep["MissingPredictions"].status == "fail"
    about_the_object = ("MissingPredictions", "PredictionSpeed", "ModelInfo")
    others = [r for r in rep.results if r.group == "Model" and r.id not in about_the_object]
    assert others and {r.status for r in others} == {"skip"}, others


# ---- the classes ----


def test_labels_compare_across_types(model):
    df = frame01(seed=1)
    df = df.assign(y=df["y"].astype(float), pred=model.predict(df[["a", "b", "c"]]))
    res = vm.ClassificationQuality().run(ds(df, prediction="pred"))
    assert res.metrics["accuracy"] > 0.8


def test_true_and_false_are_1_and_0():
    """A threshold on a score gives True or False, while the label often holds 1 and 0."""
    df = frame01(600)
    said = df["a"] + df["b"] > 0
    results = [
        vm.ClassificationQuality().run(ds(df.assign(y=y, p=p), prediction="p")).metrics
        for y in (df["y"], df["y"] == 1)
        for p in (said, said.astype(int), said.astype(float))
    ]
    assert results[0]["f1"] > 0.8 and "recall.1" in results[0] and "recall.True" in results[3]
    assert len({round(m["f1"], 9) for m in results}) == 1


def test_names_that_do_not_match():
    """Every score would be zero, without a word about why."""
    df = frame01(600)
    df["p"] = np.where(df["a"] + df["b"] > 0, "yes", "no")
    text = "the label has 0, 1, and the prediction has no, yes. Write them the same way"
    with pytest.raises(ValueError, match=text):
        vm.monitoring_suite().run(ds(df, prediction="p"))
    trained = LogisticRegression().fit(df[["a", "b"]], df["p"])
    with pytest.raises(ValueError, match=text):
        vm.performance_suite().run(ds(df, features=["a", "b"]), model=trained)
    few = ds(df.head(5), prediction="p")  # too few to tell a mix-up from a poor model
    assert vm.ClassificationQuality().run(few).metrics["f1"] == 0


def test_values_that_look_like_one_class():
    """1 and '1' are usually the same class, from two files or a CSV. A reader has to know."""
    df = pd.DataFrame({"a": range(300, 0, -1), "y": [1, "1", 0] * 100, "p": ["1", 1, 0] * 100})
    with pytest.warns(UserWarning, match="'y' holds both 1 and \"1\", which count as the same"):
        rep = vm.performance_suite().run(ds(df, prediction="p"))
    assert rep["ClassificationQuality"].metrics["f1"] == 1
    assert "give one of them another name" in rep._payload()["doubts"][0]
    plain = df.assign(y=df["y"].astype(str))  # two columns that are written in two ways
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not vm.performance_suite().run(ds(plain, prediction="p")).meta["doubts"]


def test_both_datasets_have_one_task():
    df = frame01(100).assign(p=lambda d: d["y"])
    sides = [
        ds(df, prediction="p", task=task, name=name)
        for task, name in (("classification", "Test"), ("regression", "Train"))
    ]
    text = 'Test has task="classification" and Train has task="regression"'
    with pytest.raises(ValueError, match=text):
        vm.performance_suite().run(*sides)
    one = vm.performance_suite().run(sides[0], ds(df, prediction="p"))  # one of them is enough
    assert one.meta["task"] == "classification"


# ---- amounts ----


def amounts(n=300):
    x = np.arange(float(n))
    return pd.DataFrame({"x": x, "y": x * 1.1, "p": x * 1.1 + 1})


def test_labels_that_are_no_amounts():
    """No score counts them, but they are there. Every check has to be able to run."""
    df = amounts().astype({"y": object})
    df.loc[[1, 2], "y"], df.loc[3, "y"] = [np.inf, -np.inf], "unknown"
    both = [ds(df, prediction="p", task="regression", name=name) for name in ("Test", "")]
    with pytest.warns(UserWarning, match="No score counts"):
        rep = vm.full_suite().run(*both)
    assert rep.doubts == [
        f'{who} has 2 infinite labels and 1 label that is no number ("unknown"). No score counts '
        "them."
        for who in ("Test", "The reference dataset")
    ]
    assert rep.counts["error"] == 0, rep
    assert rep["RegressionQuality"].metrics["rmse"] == pytest.approx(1)
    assert rep["MissingPredictions"].metrics["scored_rows"] == 297
    assert rep["UnlabelledSegments"].metrics["unlabelled_share"] == 0


def test_a_label_that_cannot_be_used_is_not_one_that_has_yet_to_come():
    df = amounts()
    df.loc[[1, 2], "y"], df.loc[10:14, "y"], df.loc[14:15, "p"] = np.inf, np.nan, np.nan
    data = ds(df, prediction="p", task="regression")
    with pytest.warns(UserWarning, match="The current dataset has 2 infinite labels"):
        res, labels = vm.MissingPredictions().run(data), vm.UnlabelledSegments().run(data)
    counts = {k: v for k, v in res.metrics.items() if k.endswith("rows")}
    assert counts == dict(missing_rows=2, unlabelled_rows=5, invalid_label_rows=2, scored_rows=292)
    assert "2 rows have a label that is no finite number. 5 rows have no label yet" in res.summary
    assert list(res.rows[res.rows].index) == [1, 2, 14, 15]
    assert labels.metrics["unlabelled_share"] == pytest.approx(5 / 300)
    df["p"] = df["x"]
    with pytest.warns(UserWarning):
        res = vm.MissingPredictions().run(ds(df, prediction="p", task="regression"))
    broken = [c.metric for c in res.conditions if c.status != "pass"]
    assert res.status == "warn" and broken == ["invalid_label_rows"]


def test_a_label_without_any_amount():
    df = amounts(40)
    nothing = ds(df.assign(y=np.inf), prediction="p", task="regression")
    with pytest.warns(UserWarning, match="40 infinite labels"):
        res = vm.RegressionQuality().run(nothing)
    assert res.status == "skip" and "No rows have both a label and a prediction" in res.summary
    words = df.assign(y=np.where(df["x"] > 20, "high", "low"))
    with pytest.raises(ValueError, match="'y' holds words such as \"low\", and a regression needs"):
        vm.integrity_suite().run(ds(words, task="regression"))


def test_amounts_with_signs_in_the_label():
    """Each of them would be a class of its own, or just a word."""
    df = amounts()
    df["y"] = df["y"].map("${:,.2f}".format)
    with pytest.warns(UserWarning, match=r"holds amounts as text, such as \"\$.*Make numbers"):
        assert vm.integrity_suite().run(ds(df)).meta["task"] == "classification"
    for one in (ds(df, task="regression"), ds(df, prediction="p")):
        with pytest.raises(ValueError, match=r"'y' holds amounts as text, such as \"\$"):
            vm.full_suite().run(one)


def test_a_label_can_be_sparse():
    df = amounts().assign(y=lambda d: pd.arrays.SparseArray(d["y"]))
    res = vm.RegressionQuality().run(ds(df, prediction="p", task="regression"))
    assert res.metrics["rmse"] == pytest.approx(1)


def test_amounts_that_are_stored_as_text():
    """Without a word about it, every price would be a class of its own."""
    df = amounts().astype({"y": str})
    df.loc[:4, "y"] = "unknown"
    text = "'y' holds numbers as text and words such as \"unknown\", which are taken as 296 classes"
    with pytest.warns(UserWarning, match=text):
        assert vm.integrity_suite().run(ds(df)).meta["task"] == "classification"
    with pytest.warns(UserWarning, match="5 labels .* are no numbers"):
        res = vm.RegressionQuality().run(ds(df, prediction="p", task="regression"))
    assert res.metrics["rmse"] == pytest.approx(1)
