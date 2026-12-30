"""What the model said about each row."""

import re

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame, frame01, with_scores
from validmetrics.data.mixups import as_probabilities, corrected, left_over, reaches


def test_stored_predictions_match_the_model(model):
    df = frame01(seed=1)
    X = df[["a", "b", "c"]]
    stored = df.assign(pred=model.predict(X), p=model.predict_proba(X)[:, 1])
    a = vm.ClassificationQuality().run(vm.Dataset(df, "y"), model=model)
    b = vm.ClassificationQuality().run(vm.Dataset(stored, "y", prediction="pred", proba="p"))
    c = vm.ClassificationQuality().run(vm.Dataset(stored.drop(columns="pred"), "y", proba="p"))
    assert a.metrics == pytest.approx(b.metrics) and a.metrics == pytest.approx(c.metrics)


def test_rows_without_label_or_prediction_are_left_out():
    df = pd.DataFrame(
        {
            "a": range(6),
            "y": ["None", "k", None, "k", "None", "k"],
            "p": ["None", "k", "k", None, "None", "k"],
        }
    )
    res = vm.ClassificationQuality().run(vm.Dataset(df, "y", prediction="p"))
    assert res.metrics["accuracy"] == 1.0  # "None" is a class here, a real null is not


def test_batches_without_labels():
    df = frame(600)
    df["p"] = 1 / (1 + np.exp(-df["a"] - df["b"]))
    new = df.drop(columns="y")
    kw = dict(features=["a", "b"], proba="p")
    for now, old in (
        (vm.Dataset(new, **kw), ds(df, **kw)),
        (vm.Dataset(new, **kw), vm.Dataset(new, **kw)),  # nothing names the two classes
        (ds(df.assign(y=None), **kw), ds(df, **kw)),
    ):
        rep = vm.full_suite().run(now, old)
        assert rep.counts["error"] == 0, rep
        assert rep["PredictionDrift"].status == "pass"
    only_no = ds(df[df["y"] == "no"], **kw)
    assert vm.ClassificationQuality().run(only_no, positive="yes").metrics["accuracy"] > 0.8
    assert "positive=" in vm.ClassificationQuality().run(only_no).summary


def test_what_a_model_returns_is_checked_too():
    cur = ds(frame01(300))

    def said_by(predict, proba):
        methods = dict(predict=lambda _, X: predict, predict_proba=lambda _, X: proba)
        model = type("Model", (), dict(classes_=np.array([0, 1]), **methods))()
        return vm.ClassificationQuality().run(cur, model=model)

    zeros, half = np.zeros(300, dtype=int), np.full((300, 2), 0.5)
    assert said_by(zeros, half).status == "info"
    assert said_by(zeros, half[:, 1]).metrics["roc_auc"] == 0.5  # only the positive class
    for predict, proba, message in (
        (zeros[:9], half, "predict returned 9 values for 300 rows"),
        (zeros, half[:, :1].repeat(3, axis=1), r"the shape \(300, 3\)"),
        (zeros, half * 3, "What predict_proba returned: values go from 1.5"),
        (zeros, half / 2, "300 of 300 rows don't add up to 1"),
    ):
        res = said_by(predict, proba)
        assert res.status == "error" and re.search(message, res.summary), res.summary


class Says:
    """A model that gives the same answers for any table."""

    def __init__(self, said, proba=None):
        self.said = said
        if proba is not None:
            self.classes_, self.predict_proba = ["no", "yes"], lambda _: proba

    def predict(self, X):
        return self.said


@pytest.mark.parametrize("gap", [np.nan, None, pd.NA])
@pytest.mark.parametrize("form", [list, lambda said: [[v] for v in said], pd.Series])
def test_a_gap_among_the_answers_of_a_model_is_no_class(gap, form):
    """In a list of texts, numpy would make the text 'nan' of it."""
    df = frame(300)
    said = form([gap if g == "x" else y for g, y in zip(df["g"], df["y"])])
    rep = vm.Suite("Answers", [vm.MissingPredictions(), vm.ClassificationQuality()]).run(
        ds(df), model=Says(said)
    )
    missing, quality = rep.results
    assert missing.status == "fail" and rep.meta["classes"] == 2
    assert missing.metrics["missing_rows"] == quality.metrics["missing_predictions"]
    assert quality.metrics["missing_predictions"] == (df["g"] == "x").sum()
    assert quality.metrics["f1"] == 1


def test_a_model_that_returns_more_than_its_answers():
    """Such as (answers, state). Nothing is worked out from that, and each check tells."""
    df = frame(300)
    res = vm.ClassificationQuality().run(ds(df), model=Says((df["y"].to_numpy(), None)))
    assert res.status == "error" and "predict returned 2 values for 300 rows" in res.summary


def test_a_model_that_fails_says_what_it_was_given(model):
    class Native:
        """Such as a Booster of XGBoost, which takes a matrix of its own kind."""

        def predict(self, data):
            raise TypeError(f"Expecting a matrix,\n  got {type(data).__name__}")

    cur = ds(frame01(300))
    failed = vm.ClassificationQuality().run(cur, model=Native())
    assert failed.status == "error" and failed.summary == (
        "ValueError: predict failed on a DataFrame with a, b and c: TypeError: Expecting a matrix, "
        "got DataFrame"
    )
    both = vm.ModelComparison({"old": model, "new": Native()}).run(cur)
    assert "The model 'new' can't be compared. predict failed" in both.summary


# ---- probabilities ----


def test_a_probability_can_be_any_kind_of_gap():
    df, there = frame(300), np.arange(300) >= 30
    p = pd.Series(1 / (1 + np.exp(-df["a"] - df["b"]))).where(there)
    want = vm.ClassificationQuality().run(ds(df.assign(p=p), proba="p"))
    assert want.metrics["missing_probas"] == 30
    for dtype in ("Float64", object):
        q = p.astype(dtype).where(there, pd.NA)
        table = pd.DataFrame({"no": 1 - q, "yes": q})
        for given in (table, table.to_numpy(dtype=object)):
            res = vm.ClassificationQuality().run(ds(df), model=Says(None, given), threshold=0.5)
            assert res.metrics == pytest.approx(want.metrics), res
        assert vm.ClassificationQuality().run(ds(df.assign(p=q), proba="p")).metrics == want.metrics
    none = ds(df.assign(p=df["y"], q=pd.NA), prediction="p", proba="q")
    assert vm.ClassificationQuality().run(none).metrics["missing_probas"] == 300


def test_positive_class_and_proba_mapping():
    df = pd.DataFrame({"a": range(40), "y": ["bad", "good"] * 20})
    df["p_bad"] = np.where(df["y"] == "bad", 0.9, 0.2)
    df["p_good"] = 1 - df["p_bad"]
    by_name = vm.Dataset(df, "y", features=["a"], proba={"good": "p_good", "bad": "p_bad"})
    in_order = vm.Dataset(df, "y", features=["a"], proba=["p_bad", "p_good"])
    single = vm.Dataset(df, "y", features=["a"], proba="p_bad")
    for data in (by_name, in_order, single):
        assert vm.ClassificationQuality().run(data, positive="bad").metrics["roc_auc"] == 1.0


def test_order_of_probabilities_without_names():
    """A model that doesn't tell its classes has them in order, or gives the positive one alone."""
    df = frame(600)

    class Bare:
        predict = staticmethod(lambda X: np.where(X["a"] + X["b"] > 0, "yes", "no"))

        def __init__(self, columns):
            self.columns = columns

        def predict_proba(self, X):
            p = 1 / (1 + np.exp(-(X["a"] + X["b"]).to_numpy()))
            return np.column_stack([1 - p, p])[:, self.columns]

    for columns, positive in (([0, 1], None), ([0, 1], "no"), ([1], None), ([0], "no")):
        res = vm.ClassificationQuality().run(ds(df), model=Bare(columns), positive=positive)
        assert res.metrics["roc_auc"] > 0.9, (columns, positive)


def test_values_that_are_no_probabilities():
    df = frame(600)
    p = 1 / (1 + np.exp(-df["a"] - df["b"]))
    third = pd.DataFrame({"u": p / 2, "v": p / 2, "w": 1 - p})
    three = df.assign(y=np.resize(["u", "v", "w"], 600), **third)
    split = dict(proba=["u", "v", "w"], features=["a"])
    for data, message in (
        (ds(df.assign(p=p * 100), proba="p"), "'p': values go from .* If they are percentages"),
        (ds(df.assign(p=np.log(p / (1 - p))), proba="p"), "log-odds"),
        (ds(df.assign(p="high"), proba="p"), "'p' should hold numbers from 0 to 1"),
        (ds(three.assign(w=0.0), **split), "of 600 rows don't add up to 1"),
    ):
        for run in (vm.ClassificationQuality().run, vm.full_suite().run):  # before any check
            with pytest.raises(ValueError, match=message):
                run(data)
    rounded = ds(three.round(2), **split)
    assert vm.ClassificationQuality().run(rounded).metrics["log_loss"] > 0
    column = ds(df.assign(p=p).rename(columns={"p": 7}), proba=7)  # a name need not be a string
    assert vm.ClassificationQuality().run(column).metrics["roc_auc"] > 0.8


def test_probabilities_of_another_class():
    """The positive class is a guess when you don't name it, and a list has an order."""
    df = frame(900)
    p = 1 / (1 + np.exp(-3 * (df["a"] + df["b"])))  # of yes
    df = df.assign(p=p, q=1 - p, said=np.where(p > 0.5, "yes", "no"))
    kw = dict(features=["a", "b"], prediction="said")
    assert vm.ClassificationQuality().run(ds(df, proba="p", **kw)).metrics["roc_auc"] > 0.9
    right = vm.ClassificationQuality().run(ds(df, proba="q", **kw), positive="no")
    assert right.metrics["roc_auc"] > 0.9
    for proba, settings, message in (
        (
            "q",
            {},
            "'q' should be the probability of yes, but .* said is yes .* say positive=\"no\"",
        ),
        ("p", dict(positive="no"), "'p' should be the probability of no.* say positive=\"yes\""),
        (["p", "q"], {}, "'p' should be the probability of no"),
        ({"yes": "q", "no": "p"}, {}, "Is it the wrong column"),
    ):
        with pytest.warns(UserWarning, match=message):
            rep = vm.monitoring_suite().run(ds(df, proba=proba, **kw), **settings)
        assert re.search(message, rep.meta["doubts"][0]) and rep.counts["error"] == 0
        assert rep["ClassificationQuality"].metrics["f1"] > 0.8  # that needs no probability

    three = df.assign(y=np.digitize(df["a"], [-0.5, 0.5]))  # low, medium, high in a wrong order
    three["y"] = three["y"].map({0: "low", 1: "medium", 2: "high"})
    shares = {c: 0.1 + 0.7 * (three["y"] == c) for c in ("low", "medium", "high")}
    three = three.assign(said=three["y"], **shares)
    with pytest.warns(UserWarning, match="A list goes by the order high, low, medium"):
        vm.ClassificationQuality().run(ds(three, proba=["low", "medium", "high"], **kw))


def test_labels_alone_leave_a_doubt_about_the_class():
    """The model could also be bad, or the world could have changed."""
    df = frame(900)
    p = 1 / (1 + np.exp(-3 * (df["a"] + df["b"])))
    yes, no = (ds(df.assign(p=x), features=["a", "b"], proba="p") for x in (p, 1 - p))
    with pytest.warns(UserWarning, match="'p' should be the probability of yes"):
        rep = vm.performance_suite().run(no)
    assert rep.meta["doubts"] == rep._payload()["doubts"] and len(rep.meta["doubts"]) == 1
    assert not vm.performance_suite().run(yes).meta["doubts"]
    assert not vm.performance_suite().run(no, yes).meta["doubts"]  # it was right on the reference


# ---- your own threshold ----


class Scores:
    """A model whose probability is the column x."""

    classes_ = np.array([0, 1])
    predict = staticmethod(lambda X: (X["x"] >= 0.5).astype(int))
    predict_proba = staticmethod(lambda X: np.column_stack([1 - X["x"], X["x"]]))


def test_threshold_decides_the_classes_everywhere():
    df = with_scores()
    stored, plain = ds(df, features=["x", "g"], proba="p"), ds(df, features=["x", "g"])
    want = (df["p"] >= 0.2) == df["y"]
    for data, model in ((stored, None), (plain, Scores())):
        res = vm.ClassificationQuality().run(data, model=model, threshold=0.2)
        assert res.metrics["accuracy"] == pytest.approx(want.mean())
        by_group = vm.GroupBy(vm.ClassificationQuality(), "g")
        in_u = by_group.run(data, model=model, threshold=0.2).metrics["accuracy.u"]
        assert in_u == pytest.approx(want[df["g"] == "u"].mean())
    f1 = vm.ClassificationQuality().run(plain, model=Scores(), threshold=0.2).metrics["f1"]
    both = vm.ModelComparison({"a": Scores(), "b": Scores()}, rounds=10)
    assert both.run(plain, threshold=0.2).metrics["score.a"] == pytest.approx(f1)
    # At 0 every row is called 1, so no feature can matter.
    used = vm.FeatureImportance().run(plain, model=Scores(), threshold=0)
    assert used.metrics["unused_features"] == 2
    slider = vm.ThresholdExplorer().run(stored, threshold=0.2)
    assert slider.blocks[0]["start"] == 0.2 and "At yours, 0.2," in slider.summary
    rep = vm.performance_suite().run(stored, threshold=0.2)
    facts = dict(rep._payload()["facts"])
    assert facts["Positive class"] == "1" and facts["Threshold"] == "0.2"


def test_threshold_that_makes_no_sense():
    df = with_scores(300)
    with pytest.raises(ValueError, match="from 0 to 1"):
        vm.ClassificationQuality().run(ds(df, proba="p"), threshold=30)
    no_scores = vm.ClassificationQuality().run(
        ds(df.assign(p=df["y"]), prediction="p"), threshold=0.3
    )
    assert no_scores.status == "error" and "needs probabilities" in no_scores.summary
    numbers = vm.RegressionQuality().run(ds(df, label="x", prediction="p"), threshold=0.3)
    assert numbers.status == "error" and "two classes" in numbers.summary


def test_rounded_probabilities_need_not_add_up_exactly():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.dirichlet([1, 1, 1], 300), columns=["pa", "pb", "pc"])
    df["y"] = rng.choice(["a", "b", "c"], 300)
    proba = {"a": "pa", "b": "pb", "c": "pc"}
    for digits in (1, 2, 3):
        rounded = vm.Dataset(df.round(digits), "y", proba=proba)
        assert vm.ClassificationQuality().run(rounded).status != "error"
    with pytest.raises(ValueError, match="don't add up to 1"):
        vm.ClassificationQuality().run(vm.Dataset(df.assign(pa=0.0).round(1), "y", proba=proba))


@pytest.mark.parametrize(
    "values",
    [
        [0.0] * 20,
        [0.0] * 60,  # in each row, so nothing tells how they were rounded
        [1.0, 1.0] + [0.0] * 18,
        [1.0, 0.1, 0.1],
        [0.6, 0.6, 0.0, 0.0],
        [0.2] * 10,
        [0.34, 0.34, 0.34],  # at least 1.005
        [0.4, 0.4, 0.0],  # at most 0.95
        [0.0, 0.0],
        [0.7, 0.5],
    ],
)
def test_impossible_probability_totals(values):
    columns = {str(i): f"p{i}" for i in range(len(values))}
    df = pd.DataFrame(
        {"x": range(120), "y": np.resize(list(columns), 120), **dict(zip(columns.values(), values))}
    )
    with pytest.raises(ValueError, match="don't add up to 1"):
        vm.ClassificationQuality().run(vm.Dataset(df, "y", proba=columns))


def test_a_row_of_zeros_needs_enough_classes_for_its_neighbours():
    """60 classes can all be below 0.05, and not all below 0.005."""
    one, two = np.zeros((2, 60)), np.zeros((2, 60))
    one[0, :2], two[0, :3] = 0.5, [0.25, 0.25, 0.5]
    assert corrected(as_probabilities(one, "p"))[0][1] == pytest.approx(1 / 60)
    with pytest.raises(ValueError, match="don't add up to 1"):
        as_probabilities(two, "p")


@pytest.mark.parametrize("classes", [3, 5, 10, 40, 150])
@pytest.mark.parametrize("places", [1, 2, 3])
def test_no_probability_leaves_its_rounding(classes, places):
    """What comes back could have been rounded to what you gave, and is in the same order."""
    rng, half = np.random.default_rng(classes), 0.5 / 10**places
    exact = np.vstack([rng.dirichlet(np.full(classes, a), 1500) for a in (0.1, 0.5, 5)])
    given = exact.round(places)
    p = corrected(as_probabilities(given, "p"))[0]
    assert p.sum(axis=1) == pytest.approx(1)
    assert np.abs(p - given).max() <= half + 1e-9 and p.min() >= 0 and p.max() <= 1
    order = np.argsort(given, axis=1, kind="stable")
    assert (np.diff(np.take_along_axis(p, order, 1), axis=1) >= -1e-12).all()
    uneven = np.abs(given.sum(axis=1) - 1) > 1e-9
    if uneven.any():  # and is closer to the truth than what you gave
        off, before = (((v - exact)[uneven] ** 2).mean() for v in (p, given))
        assert off < before


@pytest.mark.parametrize("classes, places", [(5, 1), (20, 1), (60, 1), (100, 2), (300, 2)])
def test_many_classes_can_be_rounded(classes, places):
    """With 20 classes, one decimal takes a third of the rows further than 0.1 from 1."""
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.full(classes, 0.3), 600)
    y = [rng.choice(classes, p=row) for row in p]
    names = {f"c{i}": f"p{i}" for i in range(classes)}
    df = pd.DataFrame(p.round(places), columns=[*names.values()]).assign(x=range(600, 0, -1))
    data = vm.Dataset(df.assign(y=[f"c{i}" for i in y]), "y", proba=names, features=["x"])
    if len({*y}) == classes:
        assert vm.ClassificationQuality().run(data).metrics["roc_auc"] > 0.5
    lost = data.df.assign(p0=0.0)  # sums far below 1 in most rows are no rounding
    lost[[*names.values()][: classes // 2]] = 0.5
    with pytest.raises(ValueError, match="don't add up to 1"):
        vm.ClassificationQuality().run(vm.Dataset(lost, "y", proba=names, features=["x"]))


def test_rows_with_a_gap_have_no_sum():
    p = np.array([[np.nan, 0.4, 0.2], [0.3, 0.3, 0.4]])
    fixed, off = corrected(as_probabilities(p, "p"))
    assert np.isnan(fixed[0]).all() and (fixed[1] == p[1]).all() and not off.any()


def test_of_two_classes_one_tells_the_other():
    p = np.array([[np.nan, 0.4], [0.3, np.nan], [np.nan, np.nan], [0.6, 0.4]])
    fixed, off = corrected(as_probabilities(p, "p"))
    assert fixed[[0, 1, 3]] == pytest.approx(np.array([[0.6, 0.4], [0.3, 0.7], [0.6, 0.4]]))
    assert np.isnan(fixed[2]).all() and off.tolist() == [True, True, False, False]


@pytest.mark.parametrize("threshold", [None, 0.5])
def test_a_gap_beside_the_positive_probability_hides_no_error(threshold):
    """Without the three wrong rows, F1 was 1."""
    y = np.tile(["no", "yes"], 60)
    df = pd.DataFrame({"x": range(120), "y": y, "yes": np.where(y == "yes", 0.9, 0.1)})
    wrong = [0, 2, 5]
    df.loc[wrong, "yes"] = 1 - df.loc[wrong, "yes"]
    df["no"] = (1 - df["yes"]).mask(df.index.isin(wrong))
    check = vm.ClassificationQuality().expect("f1", vm.gte(0.99))
    one, two = (
        check.run(vm.Dataset(df, "y", proba=proba), threshold=threshold, positive="yes")
        for proba in ("yes", {"no": "no", "yes": "yes"})
    )
    assert one.status == two.status == "fail"
    assert two.metrics.pop("rebuilt_probas") == 3 and one.metrics.pop("rebuilt_probas") == 0
    assert one.metrics == pytest.approx(two.metrics) and one.metrics["f1"] < 0.98
    assert "In 3 of 120 rows, the two probabilities don't add up to 1, or one" in two.summary


def test_a_model_with_a_gap_beside_the_positive_probability():
    """What it says at a threshold rests on the same probabilities as the scores."""

    class Model:
        classes_ = np.array(["no", "yes"])

        def predict_proba(self, X):
            p = X["x"].to_numpy(float)
            return np.column_stack([np.where(p > 0.8, np.nan, 1 - p), p])

    df = pd.DataFrame({"x": np.linspace(0, 1, 120)}).assign(y=["no"] * 60 + ["yes"] * 60)
    ctx = vm.Context(vm.Dataset(df, "y"), None, Model(), threshold=0.5, positive="yes")
    said, there = ctx.predictions.answers(df[["x"]])
    assert there.all() and ctx.predictions.there().all()
    assert (said == df["y"]).all() and (ctx.predictions.raw()[0] == df["y"]).all()


def test_a_row_of_zeros_has_probabilities_and_no_class():
    """1 of 40 is right for each of them. The first class would be made up."""
    p = np.zeros((120, 40))
    p[0, 1] = 1
    names = {str(i): f"p{i}" for i in range(40)}
    df = pd.DataFrame(p, columns=[*names.values()]).assign(y=["1"] + ["0"] * 119)
    data = vm.Dataset(df, "y", proba=names, features=[])
    missing = vm.MissingPredictions().run(data)
    assert missing.status == "fail"
    assert missing.metrics["missing_rows"] == missing.metrics["undecided_rows"] == 119
    assert missing.metrics["no_proba_rows"] == 0 and missing.metrics["chances_rows"] == 120
    assert "In 119 rows, every class has the same probability" in missing.summary
    quality = vm.ClassificationQuality().run(data)
    assert quality.metrics["evaluated_rows"] == 1 and quality.status != "pass"
    assert quality.metrics["log_loss"] == pytest.approx(np.log(40) * 119 / 120)
    saved = vm.MissingPredictions().run(vm.Reference(data).dataset)
    assert saved.metrics["missing_rows"] == 119


def test_a_tie_at_the_top_goes_to_the_first_class_and_is_told():
    """To leave them out would raise the score, because they are the hard ones."""
    df = pd.DataFrame({"y": list("abc") * 40, "a": 0.2, "b": 0.4, "c": 0.4})
    df.loc[:59, ["a", "b", "c"]] = [0.5, 0.3, 0.2]
    data = vm.Dataset(df, "y", proba={c: c for c in "abc"}, features=[])
    res = vm.MissingPredictions().run(data)
    assert res.metrics["tied_rows"] == 60 and res.metrics["missing_rows"] == 0
    assert "In 60 rows, two or more classes are the most likely one" in res.summary


def test_what_rounding_took_is_shared_by_all():
    """0.3, 0.3, 0.3 and 0 can't be 0.3, 0.3, 0.3 and 0.1, because that is no 0 after rounding. And
    dividing by the sum would make a 1 of the lone 0.2."""
    p = np.zeros((3, 21))
    p[0, :2], p[1, 0], p[2, :20] = 0.5, 0.2, 0.1
    (one, two, three), off = corrected(p)
    assert off.tolist() == [False, True, True]
    assert (one == p[0]).all() and three == pytest.approx([0.05] * 20 + [0])
    assert two == pytest.approx([0.2 + 0.8 / 21, *[0.8 / 21] * 20])
    assert corrected(np.array([[0.3, 0.3, 0.3, 0]]))[0][0] == pytest.approx([0.325] * 3 + [0.025])


@pytest.mark.parametrize(
    "row",
    [
        [0.3333, 0.3333, 0.3324],  # at most 0.99915
        [0.33333333, 0.33333333, 0.33253334],  # written with 8 decimals
        [0.3335, 0.3335, 0.3338],  # at least 1.00065
        [0.333333, 0.333333, 0.333325],
        [0.33, 0.33, 0.323],
        [0.5, 0.25, 0.234],
    ],
)
def test_no_tolerance_beyond_the_decimals(row):
    """0.001 was allowed for all rows, whatever they were rounded to."""
    with pytest.raises(ValueError, match="don't add up to 1"):
        as_probabilities(np.array([row]), "p")


@pytest.mark.parametrize("classes", [2, 3, 10, 100])
@pytest.mark.parametrize("kind", ["32 bits", "16 bits", "%.3g", "%.4g", "%.7g", "%.5f as 32 bits"])
def test_how_numbers_are_stored_is_no_reason_to_refuse_them(classes, kind):
    rng = np.random.default_rng(classes)
    logits = rng.normal(size=(1000, classes)).astype("float32") * 3
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    if kind == "16 bits":
        p = p.astype("float16")
    elif kind == "%.5f as 32 bits":
        p = p.astype(float).round(5).astype("float32")
    elif kind != "32 bits":
        p = np.array([[float(kind % v) for v in row] for row in p])
    given = as_probabilities(p, "p")
    fixed, off = corrected(given)
    assert fixed.sum(axis=1) == pytest.approx(1, abs=6e-6)
    # Of two classes, that of the first is worked out from the other one.
    step = {"16 bits": 1e-3, "%.3g": 5e-3, "%.4g": 5e-4}.get(kind, 1e-5)
    assert np.abs(fixed - given)[:, 1:].max() <= step
    if kind in ("32 bits", "%.7g"):  # nothing to tell about noise
        assert not off.any()


@pytest.mark.parametrize("places", [1, 2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("classes", [3, 6, 40])
def test_what_is_corrected_is_what_is_told(classes, places):
    exact = np.random.default_rng(places).dirichlet(np.full(classes, 0.5), 2000)
    given = as_probabilities(exact.round(places), "p")
    fixed, off = corrected(given)
    assert np.array_equal((fixed != given).any(axis=1), off)
    assert np.abs(fixed - given).max() <= 0.5 / 10**places + 1e-9
    df = pd.DataFrame(given, columns=[f"p{i}" for i in range(classes)])
    names = {str(i): f"p{i}" for i in range(classes)}
    data = vm.Dataset(df.assign(y=np.resize([*names], 2000)), "y", proba=names, features=[])
    for check in (vm.ClassificationQuality(), vm.Calibration()):
        assert check.run(data).metrics["rebuilt_probas"] == off.sum()


def test_a_report_tells_which_scores_rest_on_corrected_probabilities():
    rng = np.random.default_rng(0)
    exact = rng.dirichlet([1, 1, 1, 1], 400)
    df = pd.DataFrame(exact.round(1), columns=list("abcd")).assign(x=rng.normal(size=400))
    df["y"] = [rng.choice(["pa", "pb", "pc", "pd"], p=p) for p in exact]
    odd = int((np.abs(df[list("abcd")].sum(axis=1) - 1) > 0.05).sum())
    proba = {f"p{c}": c for c in "abcd"}
    data = vm.Dataset(df, "y", proba=proba, features=["x"])
    for check, scores in (
        (vm.ClassificationQuality(), "ROC AUC, average precision, log loss"),
        (vm.ClassificationQuality({"mine": lambda y, said, p: 1.0}), "log loss and your metrics"),
        (vm.Calibration(), "The gaps and the Brier score"),
    ):
        res = check.run(data)
        assert res.metrics["rebuilt_probas"] == odd > 0
        assert f"In {odd} of 400 rows" in res.summary and scores in res.summary
    beside = vm.ClassificationQuality().run(data, data)
    assert beside.metrics["reference_rebuilt_probas"] == odd
    assert f"In {odd} of 400 rows of the reference" in beside.summary
    saved = vm.Reference(data).dataset  # keeps them as they came, so a report can still tell
    assert vm.Calibration().run(saved).metrics["rebuilt_probas"] == odd
    clean = vm.Dataset(df.assign(**dict(zip("abcd", exact.T))), "y", proba=proba, features=["x"])
    res = vm.Calibration().run(clean)
    assert res.metrics["rebuilt_probas"] == 0 and "add up" not in res.summary


def test_of_two_classes_the_positive_one_counts_as_you_gave_it():
    """0.45 and 0.55 are 0.5 and 0.6 when halves are rounded up. One column or two, the scores and
    the thresholds are the same."""
    rng = np.random.default_rng(0)
    p = rng.random(400).round(2)
    df = pd.DataFrame({"x": rng.normal(size=400), "y": np.where(rng.random(400) < p, "yes", "no")})
    for name, v in (("yes", p), ("no", 1 - p)):
        df[name] = np.floor(v * 10 + 0.5 + 1e-9) / 10
    two = vm.Dataset(df, "y", proba={"no": "no", "yes": "yes"}, features=["x"])
    one = vm.Dataset(df, "y", proba="yes", features=["x"])
    odd = int((df["yes"] + df["no"] > 1.05).sum())
    for make in (vm.ClassificationQuality, vm.Calibration, vm.ThresholdExplorer, vm.GainsCurve):
        a, b = (make().run(d, threshold=0.6) for d in (one, two))
        assert a.metrics.pop("rebuilt_probas") == 0 and b.metrics.pop("rebuilt_probas") == odd > 0
        assert a.metrics == pytest.approx(b.metrics)
        assert "that of yes exactly as you gave it" in b.summary


def test_a_threshold_is_about_the_probability_you_gave():
    """0.7 and 0.31 are rounded. The positive class has 0.31, and not 0.307."""
    df = pd.DataFrame(
        {"x": range(60, 0, -1), "y": ["no", "yes"] * 30, "n": 0.7, "p": [0.2, 0.31] * 30}
    )
    df["n"] = np.where(df["y"] == "yes", 0.7, 0.8)
    data = vm.Dataset(df, "y", proba={"no": "n", "yes": "p"})
    res = vm.ClassificationQuality().run(data, threshold=0.31, positive="yes")
    assert res.metrics["accuracy"] == 1


@pytest.mark.parametrize("bits", ["float64", "float32", "float16"])
def test_what_a_probability_leaves_over_reaches_a_threshold_as_it_would_itself(bits):
    """1 - 0.8 is 0.19999999999999996, and with fewer bits it is further off."""
    df = pd.DataFrame({"x": range(120), "y": ["no", "yes"] * 60})
    df["p"] = np.where(df["y"] == "yes", 0.2, 0.1).astype(bits)
    df["n"] = np.where(df["y"] == "yes", 0.8, 0.9).astype(bits)
    settings = dict(label="y", features=["x"], proba={"no": "n", "yes": "p"})
    res = vm.ClassificationQuality().run(vm.Dataset(df, **settings), threshold=0.2)
    assert res.metrics["f1"] == 1
    df.loc[df["y"] == "yes", "p"] = np.nan
    for gaps in (df, df.assign(p=np.nan)):
        data = vm.Dataset(gaps, **settings)
        res = vm.ClassificationQuality().run(data, threshold=0.2)
        assert res.metrics["f1"] == 1
        assert res.metrics["roc_auc"] == 1
        assert vm.ThresholdExplorer().run(data, threshold=0.2).metrics["best_f1"] == 1


@pytest.mark.parametrize("gap", [None, 1, slice(1, 3)])
def test_a_row_with_gaps_says_nothing_about_how_others_were_rounded(gap):
    matrix = np.zeros((120, 40))
    matrix[:119, 1] = 1
    for cells in ((), slice(None), 0, 1):  # all of the row is missing, or one number of it
        p = matrix.copy()
        if gap is not None:
            p[gap, cells] = np.nan
        names = [f"p{k}" for k in range(40)]
        df = pd.DataFrame(p, columns=names).assign(x=1.5, y=["1"] * 119 + ["0"])
        data = vm.Dataset(df, "y", proba={str(k): f"p{k}" for k in range(40)}, features=["x"])
        res = vm.MissingPredictions().run(data)
        assert res.status in ("warn", "fail") and res.metrics["undecided_rows"] == 1
        assert res.metrics["missing_rows"] == 1 + int(np.isnan(p).any(axis=1).sum())
    p[5, 1] = 0.123456789  # a complete row with so many decimals does say something
    p[5, 2] = 1 - p[5, 1]
    with pytest.raises(ValueError, match="1 of 120 rows don't add up to 1"):
        as_probabilities(p, "They")


@pytest.mark.parametrize("bits", ["float32", "float16"])
def test_short_numbers_reach_a_threshold_as_in_numpy(bits):
    y = ["no", "yes"] * 60
    for k in range(5, 100, 5):
        stored = np.array([k / 100 - 0.01, k / 100] * 60, dtype=bits)
        data = vm.Dataset(pd.DataFrame({"x": range(120), "y": y, "p": stored}), "y", proba="p")
        res = vm.ClassificationQuality().run(data, threshold=k / 100)
        assert res.metrics["f1"] == 1, k
        shown = vm.ThresholdExplorer().run(data, threshold=k / 100)
        assert "At yours" in shown.summary and "it is the same" in shown.summary


def test_a_threshold_close_to_a_stored_number_is_another_one():
    exact = np.array([0.5, 0.5001])
    assert reaches(exact, 0.5001).tolist() == [False, True]
    near = np.array([0.69, 0.7 - 1e-9, 0.7, np.nan])
    assert reaches(near, 0.7).tolist() == [False, False, True, False]


def test_every_hundredth_is_left_over_exactly():
    hundredths = np.arange(101)
    for bits in ("float64", "float32", "float16"):
        no = ((100 - hundredths) / 100).astype(bits).astype(float)
        assert (left_over(no) == hundredths / 100).all()
    many = np.random.default_rng(0).random(1000)
    assert np.abs(left_over(many) - (1 - many)).max() < 1e-15
    assert np.isnan(left_over(np.array([np.nan, 0.8]))).tolist() == [True, False]


@pytest.mark.parametrize("bits", ["float64", "float32", "float16"])
def test_a_model_with_one_probability_when_the_other_class_is_the_positive_one(bits):
    class Model:
        classes_ = np.array(["no", "yes"])

        def predict_proba(self, X):  # only that of yes
            return X["x"].to_numpy(dtype=bits)

    df = pd.DataFrame({"x": [0.8, 0.9] * 60, "y": ["no", "yes"] * 60})
    res = vm.ClassificationQuality().run(
        vm.Dataset(df, label="y"), model=Model(), positive="no", threshold=0.2
    )
    assert res.metrics["f1"] == 1


def test_precision_is_local_to_each_probability_row():
    df = pd.DataFrame({"x": range(120), "y": list("abc") * 40, "pa": 0.3, "pb": 0.3, "pc": 0.3})
    df.loc[0, ["pa", "pb", "pc"]] = [0.33, 0.33, 0.34]
    data = vm.Dataset(df, "y", proba={"a": "pa", "b": "pb", "c": "pc"})
    assert vm.ClassificationQuality().run(data).metrics["log_loss"] > 0


def test_rounded_probabilities_are_consistent_across_scores():
    df = pd.DataFrame({"x": range(120), "y": list("abc") * 40, "pa": 0.3, "pb": 0.3, "pc": 0.3})
    df["pa"] = 0.4 - 0.1 * (df.index % 2)  # in every other row, all have 0.3
    data, given = vm.Dataset(df, "y", proba={"a": "pa", "b": "pb", "c": "pc"}), df.copy()
    right = np.where(df.index % 2, 1 / 3, np.where(df["y"] == "a", 0.4, 0.3))
    loss = vm.ClassificationQuality().run(data).metrics["log_loss"]
    assert loss == pytest.approx(-np.log(right).mean())
    assert vm.Calibration().run(data).metrics["brier"] == pytest.approx(2 / 3, abs=0.01)
    pd.testing.assert_frame_equal(df, given)
