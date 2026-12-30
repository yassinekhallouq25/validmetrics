"""Metrics of your own, next to the built-in ones."""

import json

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame


def right_answers(check):
    """Data on which every built-in score of this check is perfect."""
    if check is vm.ClassificationQuality:
        return ds(frame(300).assign(p=lambda d: d["y"]), prediction="p")
    amounts = frame(300).assign(y=lambda d: d["b"] + 9, p=lambda d: d["b"] + 9)
    return ds(amounts, prediction="p", task="regression")


BOTH = pytest.mark.parametrize("check", [vm.ClassificationQuality, vm.RegressionQuality])


def test_scorers_need_a_name_of_their_own():
    for name in ("f1", "f1.yes", "reference_accuracy", "noise.f1", "roc_auc.yes"):
        with pytest.raises(ValueError, match="Reserved"):
            vm.ClassificationQuality({name: lambda *_: 1})
    with pytest.raises(ValueError, match="Reserved"):
        vm.RegressionQuality({"rmse": lambda *_: 0})


@BOTH
@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan, None, pd.NA], ids=str)
def test_a_metric_without_a_value_never_passes(check, value):
    mine, data = {"extra": lambda *_: value}, right_answers(check)
    for op in (vm.gte(0.99), vm.lt(1), vm.between(-1e9, 1e9), vm.eq(np.inf)):
        res = check(mine).without_defaults().expect("extra", op).run(data)
        (limit,) = res.conditions
        assert res.status in ("warn", "fail") and limit.status in ("skip", "fail"), op
        # Results, exports and pages all say the same: there is no value, and why.
        assert res.metrics["extra"] is limit.value is None and "your function returned" in limit.why
        stored = json.loads(res._as_report().to_json())["checks"][0]
        assert stored["metrics"]["extra"] is stored["conditions"][0]["value"] is None
        assert stored["conditions"][0]["status"] == limit.status
        (gauge,) = res._as_report()._payload()["checks"][0]["gauges"]
        assert gauge["value"] is None and "your function returned" in gauge["limit"]
    alone = check(mine).run(data)
    assert alone.summary.endswith(
        "Extra has no value, because your function returned "
        + (f"{None if value is pd.NA else value}.")
    )


@BOTH
def test_an_infinite_metric_can_still_break_its_limit(check):
    """It did before, and a limit that no longer fails would be a step back."""
    endless = check({"extra": lambda *_: np.inf}).expect("extra", vm.lt(1))
    res = endless.run(right_answers(check))
    assert res.status == "fail" and res.accept == ""
    assert res.conditions[-1].why == "your function returned inf"


@BOTH
def test_a_metric_that_goes_wrong_is_named(check):
    def broken(*_):
        return 1 / 0

    data = right_answers(check)
    res = check({"extra": broken}).run(data)
    assert res.status == "error" and "'extra' failed: ZeroDivisionError" in res.summary
    res = check({"extra": lambda *_: [1, 2]}).run(data)
    assert res.status == "error" and "'extra' returned a list, not a number" in res.summary


def test_every_score_tells_how_many_rows_stand_behind_it():
    n = 1000
    df = frame(n).assign(p=lambda d: d["y"], when=pd.date_range("2026-01-01", periods=n))
    df.loc[:99, "y"] = None  # no label yet
    df.loc[90:139, "p"] = None  # no prediction, for forty of those with a label
    data = ds(df, prediction="p", datetime="when", features=["a", "b", "g"])
    amounts = df.assign(y=df["a"].where(df["y"].notna()), p=df["a"].where(df["p"].notna()))
    amounts = ds(amounts, prediction="p", task="regression", features=["a", "b", "g"])
    checks = {
        vm.ClassificationQuality(): data,
        vm.RegressionQuality(): amounts,
        vm.GroupFairness("g"): data,
        vm.WeakSegments(): data,
        vm.QualityOverTime(): data,
        vm.SegmentHeatmap("a", "g", bins=3): data,
    }
    for check, given in checks.items():
        found = check.run(given).metrics
        rows = found["total_rows"], found["missing_predictions"], found["evaluated_rows"]
        assert rows == (1000, 40, 860) and found["excluded_rows"] == 140, check.id
        assert found["label_coverage"] == 0.9, check.id
        assert found["prediction_coverage"] == pytest.approx(860 / 900), check.id
        assert vm.Suite("One", [check]).run(given).to_html()
    others = {vm.ConfusionMatrix(): data, vm.RegressionErrors(): amounts}
    for check, given in {**checks, **others, vm.BaselineComparison(): data}.items():
        said = check.run(given, given).summary
        assert "40 rows have no prediction and don't count" in said, check.id
    sizes = pd.DataFrame({"g": ["x"] * 400 + ["y"] * 400 + ["z"] * 20, "y": ["a", "b"] * 410})
    found = vm.GroupFairness("g").run(ds(sizes.assign(p=sizes["y"]), prediction="p")).metrics
    assert (found["evaluated_rows"], found["compared_rows"]) == (820, 800)  # z is too small
    with pytest.raises(ValueError, match="Reserved"):
        vm.ClassificationQuality({"evaluated_rows": lambda *_: 1})


def test_every_judged_score_needs_most_of_the_rows():
    """However good it is for the others, wherever a check tells how many rows are behind it."""
    heatmap = vm.SegmentHeatmap("a", "b", bins=3).expect("lowest_cell", vm.gte(0))
    checks = [*vm.performance_suite().checks, vm.GroupFairness("g"), heatmap]
    suite = vm.Suite("All", [check for check in checks if check.id != "MissingPredictions"])

    def warnings(without):
        df = frame(1000).assign(when=pd.date_range("2026-01-01", periods=1000))
        said = df["y"].where(df.index % 25 > 0, "no").where(df.index >= without)
        data = ds(df.assign(p=said), prediction="p", datetime="when", features=["a", "b", "g"])
        rep = suite.run(data, data)
        judged = [r for r in rep.results if "prediction_coverage" in r.metrics and r.conditions]
        assert len(judged) == 6
        return [r for r in judged if "prediction_coverage" in warned(r)]

    assert len(warnings(60)) == 6 and not warnings(50)


def rated(n, first):
    """Rows with a good prediction, of which only the first ones have a probability as well."""
    df = frame(n)
    p = np.where(df["y"] == "yes", 0.9, 0.1)
    df["p"], df["q"] = df["y"], np.where(np.arange(n) < first, p, np.nan)
    return ds(df, prediction="p", proba="q", features=["a", "b"])


ONLY_PROBA = {
    vm.Calibration: ("excess_gap", vm.lt(0.5)),
    vm.ThresholdExplorer: ("best_f1", vm.gte(0.9)),
    vm.GainsCurve: ("lift_at_10", vm.gte(1)),
}


@pytest.mark.parametrize("check", ONLY_PROBA)
def test_a_few_probabilities_do_not_speak_for_all_rows(check):
    few, most = rated(400, 10), rated(400, 390)
    for data, rows in ((few, 10), (most, 390)):
        res = check().run(data)
        assert res.metrics["evaluated_rows"] == rows and res.metrics["missing_probas"] == 400 - rows
        assert res.metrics["proba_coverage"] == rows / 400
        assert f"{400 - rows} rows have no probability and don't count." in res.summary
    limit = ONLY_PROBA[check]
    assert check().expect(*limit).run(most).status == "pass"
    res = check().expect(*limit).run(few)
    assert res.status == "warn"
    assert [c.metric for c in res.conditions if c.status == "warn"] == ["proba_coverage"]
    fine = check().expect(*limit).expect("proba_coverage", vm.gte(0.02))  # you know better
    assert fine.run(few).status == "pass"
    about_rows = check().expect("evaluated_rows", vm.gte(5)).run(few)
    assert about_rows.status == ("warn" if check is vm.Calibration else "pass")


def test_what_to_do_when_the_score_is_fine_and_answers_are_missing():
    check = vm.ClassificationQuality().expect("roc_auc", vm.gte(0.9))
    assert "why these rows got no answer" in check.run(rated(400, 10)).advice
    poor = check.expect("f1", vm.gt(1)).run(rated(400, 10))
    assert poor.status == "fail" and poor.advice == check.advice  # which is about the model


def test_which_rows_a_limit_needs():
    """One on a score of classes needs predictions, and one on ROC AUC needs probabilities too."""
    few = rated(400, 10)

    def judged(*limits, data=few, before=None, **scorers):
        check = vm.ClassificationQuality(scorers)
        for metric in limits:
            check.expect(metric, vm.gte(0.9))
        res = check.run(data, before)
        assert res.metrics["evaluated_rows"] + res.metrics["missing_predictions"] == 400
        return res.status, [c.metric for c in res.conditions if c.status == "warn"]

    def mine(true, said, proba):
        return 1.0

    assert judged() == ("info", [])
    assert judged("f1") == ("pass", []) and judged("f1.yes") == ("pass", [])
    assert judged("roc_auc") == judged("f1", "average_precision") == ("warn", ["proba_coverage"])
    assert judged("mine", mine=mine) == ("warn", ["scorer_coverage"])
    assert judged("roc_auc", data=rated(400, 390)) == ("pass", [])
    unsaid = few.df.assign(p=few.df["p"].where(few.df.index < 20))
    without = ds(unsaid, prediction="p", features=["a", "b"])
    assert judged("f1", data=without) == ("warn", ["prediction_coverage"])
    assert judged(data=without) == ("info", []) and judged(before=few) == ("pass", [])
    assert judged(data=without, before=few) == ("warn", ["prediction_coverage"])
    assert judged("mine", data=without, mine=mine) == ("warn", ["scorer_coverage"])
    amounts = unsaid.assign(y=unsaid["a"], p=unsaid["a"].where(unsaid.index < 20))
    amounts = ds(amounts, prediction="p", task="regression", features=["a", "b"])
    assert vm.RegressionQuality().expect("rmse", vm.lt(1)).run(amounts).status == "warn"
    assert vm.RegressionQuality().run(amounts).status == "info"
    whole = ds(few.df.assign(y=few.df["a"], p=few.df["a"]), prediction="p", features=["a", "b"])
    assert vm.RegressionQuality().run(amounts, whole).status == "warn"
    assert vm.RegressionQuality().run(whole, whole).status == "pass"


N = 200
ROW, ALL = np.arange(N), np.ones(N, dtype=bool)


def answers(said=ALL, rated=ALL):
    """Rows of a model that is always right, where only some have a prediction or a probability."""
    df = frame(N)
    p = pd.Series(np.where(df["y"] == "yes", 0.9, 0.1))
    df = df.assign(p=df["y"].where(said), q=p.where(rated))
    return ds(df, prediction="p", proba="q", features=["a", "b"])


def warned(res):
    return [c.metric for c in res.conditions if c.status == "warn"]


GAPS = pytest.mark.parametrize(
    "said, rated, gets",
    [
        (ROW < 2, ALL, 2),
        (ALL, ROW < 2, 2),
        (ROW >= 10, ROW < 190, 180),  # 95% have one of them, but not the same rows
        (ROW >= 10, ROW >= 10, 190),
        (ROW < 190, ~ALL, 190),  # no row has both, so it gets those with a prediction
    ],
    ids=["few predictions", "few probabilities", "other rows", "the same rows", "one of them"],
)


@GAPS
def test_your_own_metric_speaks_for_the_rows_that_it_gets(said, rated, gets):
    got, data = [], answers(said, rated)

    def mine(true, predicted, proba):
        got.append(len(true))
        return float((true == predicted).mean())

    res = vm.ClassificationQuality({"mine": mine}).expect("mine", vm.gte(0.99)).run(data)
    assert got == [gets] and res.metrics["mine"] == 1
    rows = res.metrics["scorer_coverage"], res.metrics["missing_for_scorers"]
    assert rows == (gets / N, N - gets)
    enough = gets >= 0.95 * N
    assert res.status == ("pass" if enough else "warn")
    assert warned(res) == ([] if enough else ["scorer_coverage"])
    assert ("or your own metrics" in res.summary) != enough
    assert ("why these rows got no answer" in res.advice) != enough
    assert "scorer_coverage" not in vm.ClassificationQuality().run(data).metrics


@GAPS
def test_gaps_on_both_sides_are_told_in_the_same_words(said, rated, gets):
    check, gaps = vm.ClassificationQuality({"mine": lambda *_: 1.0}), answers(said, rated)
    here = check.run(gaps).summary.removeprefix("F1 is 1.000. ")
    before = check.run(answers(), gaps).summary
    there = before.removeprefix("F1 is 1.000, against 1.000 on the reference. ")
    assert here and there.replace("On the reference, ", "").casefold() == here.casefold()
    assert before.count("On the reference, ") == here.count(".")


def classes(df, first):
    return ds(df.assign(p=df["y"].where(ROW < first)), prediction="p")


def amounts(df, first):
    df = df.assign(y=df["a"], p=df["a"].where(ROW < first))
    return ds(df, prediction="p", task="regression")


def several(df, first):
    labels = df["y"].map(lambda v: [v])
    return vm.Dataset(df.assign(y=labels, p=labels.where(ROW < first)))


@pytest.mark.parametrize(
    "check, data, score, other, limit",
    [
        (vm.ClassificationQuality, classes, "f1", "accuracy", vm.gte(0.9)),
        (vm.RegressionQuality, amounts, "rmse", "mae", vm.lt(0.1)),
        (lambda: vm.MultilabelQuality("y", "p"), several, "f1", "recall", vm.gte(0.9)),
    ],
    ids=["classes", "amounts", "several labels"],
)
def test_a_few_rows_of_the_reference_can_not_judge(check, data, score, other, limit):
    """``data`` has a right prediction for its first rows, and none for the others."""
    now, most, few, none = (data(frame(N), first) for first in (N, 190, 2, 0))
    lacking, share = "missing_predictions", "reference_prediction_coverage"
    assert check().run(now, most).status == "pass"
    res = check().run(now, few)
    assert res.status == "warn" and warned(res) == [share]
    names = (f"reference_{score}", share, f"reference_{lacking}", "reference_evaluated_rows")
    assert [res.metrics[k] for k in names] == [res.metrics[score], 0.01, 198, 2]
    assert "On the reference, 198 rows have no prediction and don't count." in res.summary
    assert "why these rows got no answer" in res.advice
    # A limit that needs no reference is judged as it is without one.
    beside = check().expect(other, limit).run(now, few)
    assert warned(beside) == [share] and beside.conditions[-1].status == "pass"
    for before in (few, none, None):
        assert check().expect(score, limit).run(now, before).status == "pass"
    # You can move this limit too. Then it needs a reference as well.
    moved = check().expect(share, vm.gte(0.01), severity="warn")
    assert moved.run(now, few).status == "pass"
    assert "could not be tested, because it has no value here" in moved.run(now).summary
    nothing = check().run(now, none)
    assert nothing.status == "info" and nothing.metrics[score] is not None
    why = "no rows have both a label and a prediction"
    assert f"The reference has nothing to compare with: {why}." in nothing.summary


def some_right(n, right, rng, kind):
    """Rows of a model that is right in this share of them, or for amounts, off by so much less."""
    y = rng.choice(["a", "b", "c"], n)
    said = np.where(rng.random(n) < right, y, rng.choice(["a", "b", "c"], n))
    df = pd.DataFrame({"x": range(n), "y": y, "p": said})
    if kind == "amounts":
        df["y"], df["p"] = rng.normal(size=n), rng.normal(size=n) * 0.1 / right
        return ds(df.assign(p=df["y"] + df["p"]), prediction="p", task="regression")
    if kind == "several labels":
        return vm.Dataset(df.assign(y=[[v] for v in df["y"]], p=[[v] for v in df["p"]]))
    return ds(df, prediction="p")


@pytest.mark.parametrize("kind", ["classes", "amounts", "several labels"])
def test_a_reference_of_a_few_rows_can_not_blame_the_model(kind):
    """All of them can be right by chance, and then any mistake now looks like a drop."""
    check, rng = vm.ClassificationQuality(), np.random.default_rng(0)
    if kind != "classes":
        check = vm.RegressionQuality() if kind == "amounts" else vm.MultilabelQuality("y", "p")

    def runs(rows, right):
        for _ in range(25):
            now, before = some_right(300, right, rng, kind), some_right(rows, 0.9, rng, kind)
            yield check.run(now, before)

    for rows in (3, 10):  # nothing changed
        found = [*runs(rows, 0.9)]
        assert sum(res.status != "pass" for res in found) <= 1
        assert all(res.weak for res in found if res.status == "pass")
    assert sum(res.status != "pass" for res in runs(60, 0.4)) >= 24  # and this is noticed


def test_which_rows_of_the_reference_a_limit_needs():
    """Those with the same answers as here, and only when the limit compares with them."""
    drop, close = vm.no_worse_than_reference(0.1), vm.near_reference(0.1)

    def mine(true, said, proba):
        return 1.0

    def judged(metric, limit, said=ALL, rated=ALL):
        check = vm.ClassificationQuality({"mine": mine}).expect(metric, limit)
        res = check.run(answers(), answers(said, rated))
        assert res.metrics[f"reference_{metric}"] is not None
        return [name.partition("_")[2] for name in warned(res)]

    few = ROW < 10
    assert judged("accuracy", drop, rated=few) == []
    assert judged("roc_auc", drop, rated=few) == ["proba_coverage"]
    assert judged("roc_auc", vm.gte(0.9), rated=few) == []
    assert judged("mine", close, rated=few) == ["scorer_coverage"]
    assert judged("mine", vm.gte(0.9), rated=few) == []
    # The limit on F1 is still that of the check, which compares.
    assert judged("mine", drop, said=few) == ["prediction_coverage", "scorer_coverage"]
    assert judged("f1", vm.gte(0.9), said=few) == []
    assert judged("f1.yes", drop, said=few) == ["prediction_coverage"]


def test_no_limit_holds_on_a_few_predictions():
    """Two right answers say nothing about the other 998 rows."""
    df = frame(1000)
    data = ds(df.assign(p=df["y"].where(df.index % 500 == 0)), prediction="p", features=["a", "b"])
    plain, table = vm.ConfusionMatrix(), vm.ConfusionMatrix().expect("worst_recall", vm.gte(0.5))
    assert plain.run(data).status == "info"  # nothing is judged
    amounts = df.assign(y=df["a"], p=df["a"].where(df.index % 50 == 0))
    amounts = ds(amounts, prediction="p", task="regression", features=["a", "b"])
    lean = vm.RegressionErrors()
    yours = vm.RegressionErrors().expect("relative_bias", vm.lt(0.5))
    rival = vm.BaselineComparison().expect("certainty", vm.gte(0))
    for check, given in ((table, data), (lean, amounts), (yours, amounts), (rival, amounts)):
        res = check.run(given, given)
        assert res.status == "warn" and warned(res) == ["prediction_coverage"], check.id
        assert "Find out why these rows got no answer" in res.advice
        fewer = check.expect("prediction_coverage", vm.gte(0.001))
        assert fewer.run(given, given).status == "pass", check.id
