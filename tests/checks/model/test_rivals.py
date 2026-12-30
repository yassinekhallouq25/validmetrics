"""Against simple models, and models against each other."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame


class Fixed:
    """A model whose accuracy is known."""

    def __init__(self, truth, right, seed=0):
        rng = np.random.default_rng(seed)
        opposite = np.where(truth == "yes", "no", "yes")
        self.out = np.where(rng.random(len(truth)) < right, truth, opposite)

    def predict(self, X):
        return self.out[X.index]


def test_model_comparison():
    df = frame(1500)

    def compare(a, b):
        models = {"a": Fixed(df["y"], a, 1), "b": Fixed(df["y"], b, 2)}
        return vm.ModelComparison(models).run(ds(df))

    clear, close = compare(0.9, 0.7), compare(0.8, 0.8)
    assert clear.metrics["lead_is_real"] > 0.99 and clear.summary.startswith("a beats b")
    assert close.metrics["lead_is_real"] < 0.95 and "chance" in close.summary
    same = Fixed(df["y"], 0.8)
    even = vm.ModelComparison({"a": same, "b": same}).run(ds(df))
    assert even.summary == "a and b do equally well."


def share_right(least=0.0):
    """A score that only exists from some share of right answers on."""

    def score(true, said):
        right = float((true == said).mean())
        return right if right >= least else np.nan

    return score


@pytest.mark.parametrize("names", [("broken", "good"), ("good", "broken")])
def test_a_model_without_a_score_never_wins(names):
    df = frame(600)
    models = {"broken": Fixed(df["y"], 0.3), "good": Fixed(df["y"], 0.9), "ok": Fixed(df["y"], 0.7)}

    def compare(*names, least=0.6):
        some = {name: models[name] for name in names}
        return vm.ModelComparison(some, scorer=share_right(least)).run(ds(df))

    res = compare(*names)
    assert res.metrics["best_score"] > 0.85 and res.metrics["score.broken"] is None
    assert res.metrics["lead"] is None and res.metrics["coverage"] == 0.5
    assert res.summary == (
        "Only good has a score, so there is nothing to compare it with. "
        "Not checked: broken (its score is nan)."
    )
    res = compare(*names, "ok")
    assert res.summary.startswith("good beats ok") and "broken (its score is nan)" in res.summary
    assert [i["label"] for i in res.blocks[0]["items"]] == ["good", "ok"]
    assert [row[0] for row in res.blocks[1]["rows"]] == ["good", "ok", "broken"]
    none = compare(*names, least=1.1)
    assert none.status == "skip" and none.summary.startswith("No model to check: ")
    limited = vm.ModelComparison(models, scorer=share_right(1.1)).expect("lead", vm.gt(0))
    assert limited.run(ds(df)).status == "skip"


def test_a_score_that_random_rows_can_lack():
    """Such as ROC AUC, which needs rows of two classes."""
    df, asked = frame(400), []
    models = {"a": Fixed(df["y"], 0.9), "b": Fixed(df["y"], 0.8)}

    def compare(times):
        """The score exists for all rows, and then for so many of ten samples."""

        def score(true, said):
            asked.append(1)
            if len(asked) > 2 and len(asked) % 20 >= 2 * times:
                raise ValueError("Only one class present")
            return (true == said).mean()

        asked.clear()
        check = vm.ModelComparison(models, scorer=score).expect("lead_is_real", vm.gte(0.9))
        return check.run(ds(df))

    most, few = compare(8), compare(3)
    assert most.status == "pass" and most.metrics["lead_is_real"] > 0.99
    assert few.status == "warn" and few.metrics["lead_is_real"] is None
    assert few.summary.startswith("a is ahead of b, but the lead could be chance.")
    assert "most random samples of the rows have no score" in few.summary
    for res in (most, few):
        assert np.isfinite(res.data["models"][["score", "low", "high"]]).all(axis=None)


def test_a_model_of_amounts_with_gaps_in_its_answers():
    df = frame(300).assign(y=lambda d: d["b"])

    class Shifted:
        def __init__(self, by, gaps=0):
            self.by, self.gaps = by, gaps

        def predict(self, X):
            return np.where(np.arange(len(X)) < self.gaps, np.nan, X["b"] + self.by)

    models = {"gaps": Shifted(0, 5), "near": Shifted(0.1), "far": Shifted(1)}
    res = vm.ModelComparison(models).run(ds(df, task="regression"))
    assert res.metrics["best_score"] == pytest.approx(0.1) and res.metrics["score.gaps"] is None
    assert "Not checked: gaps (no finite number for 5 rows)." in res.summary


class Sure:
    """It gives the same probability to all rows but the first ones, which get none."""

    classes_ = ["no", "yes"]

    def __init__(self, p, gaps=0):
        self.p, self.gaps = p, gaps

    def predict_proba(self, X):
        p = np.where(np.arange(len(X)) < self.gaps, np.nan, self.p)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        said = np.where(np.arange(len(X)) < self.gaps, None, "yes" if self.p > 0.5 else "no")
        return said.astype(object)


@pytest.mark.parametrize("threshold", [None, 0.5])
@pytest.mark.parametrize("gaps", [1, 300])
def test_a_model_without_an_answer_never_wins(threshold, gaps):
    """A gap is below any threshold, but that doesn't make it a "no"."""
    df = frame(300).assign(y=["yes"] * 15 + ["no"] * 285)
    models = {"broken": Sure(0.1, gaps), "always yes": Sure(0.9), "always no": Sure(0.1)}
    res = vm.ModelComparison(models).run(ds(df), threshold=threshold)
    assert res.summary.startswith("always no beats always yes")
    many = "1 row" if gaps == 1 else "300 rows"
    assert res.left_out == {"broken": f"no prediction for {many}"}
    assert res.metrics["score.broken"] is None and res.metrics["coverage"] == 2 / 3
    limit = vm.ModelComparison(models).expect("score.broken", vm.gt(0.1))
    judged = limit.run(ds(df), threshold=threshold)
    assert judged.status == "warn" and "because the model has none" in judged.summary
    none = {"a": Sure(0.1, gaps), "b": Sure(0.9, gaps)}
    assert vm.ModelComparison(none).run(ds(df), threshold=threshold).status == "skip"


@pytest.mark.parametrize("amount", [False, True])
def test_nothing_beats_a_simple_model_without_a_mistake(amount):
    """Then a perfect model is not to blame. One that brings nothing still is."""

    def judged(answer, **changes):
        sides = [frame(800, seed=seed) for seed in (1, 2)]
        sides = [d.assign(y=np.where(d["a"] > 0, *(9, 1) if amount else "yn")) for d in sides]
        task = "regression" if amount else "classification"
        sides = [ds(d.assign(p=answer(d)), prediction="p", task=task) for d in sides]
        return vm.BaselineComparison().run(*sides)

    perfect = judged(lambda d: d["y"])
    assert perfect.metrics["best_simple_score"] == (0 if amount else 1)
    assert perfect.status == "warn" and "is not clearly better than" in perfect.summary
    nearly = judged(lambda d: d["y"].where(d.index > 9, d["y"].iloc[::-1].to_numpy()))
    assert nearly.metrics["certainty"] < 0.1
    assert nearly.status == ("fail" if amount else "warn")  # 1% worse, or infinitely worse
    useless = judged(lambda d: d["y"].mode()[0] if not amount else 5.0)
    assert useless.metrics["certainty"] == 0 and useless.status == "fail"


@pytest.mark.parametrize("worse, status", [(0.02, "warn"), (0.2, "fail")])
def test_slightly_behind_a_small_tree(worse, status):
    """A tree knows all there is about simple data. A model that is 2% behind is not broken."""
    sides = [frame(3000, seed=seed) for seed in (1, 2)]
    for i, d in enumerate(sides):
        rng, best = np.random.default_rng(i), np.where(d["a"] > 0, 9.0, 1.0)
        d["y"] = best + rng.normal(size=len(d))
        d["p"] = best + rng.normal(size=len(d)) * np.sqrt((1 + worse) ** 2 - 1)
    res = vm.BaselineComparison().run(*(ds(d, prediction="p", task="regression") for d in sides))
    assert res.metrics["constant_certainty"] == 1 and res.metrics["certainty"] < 0.1
    assert res.status == status and ("slightly behind" in res.summary) == (status == "warn")


def test_as_good_as_a_small_tree_is_no_failure():
    """On easy data, both make the few mistakes that nobody can avoid."""
    sides = [frame(800, seed=seed) for seed in (1, 2)]
    for d in sides:
        d["p"] = np.where(d["a"] > 0, "y", "n")
        d["y"] = d["p"].where(np.random.default_rng(3).random(800) > 0.05, "n")
    res = vm.BaselineComparison().run(*(ds(d, prediction="p") for d in sides))
    assert res.metrics["gain"] == 0 and 0 < res.metrics["best_simple_score"] < 1
    assert res.status == "warn" and "is not clearly better than" in res.summary
    # To say the same about every row is still worth nothing.
    lazy = [
        ds(d.assign(p="n", y=d["y"].sample(frac=1, random_state=4).to_numpy()), prediction="p")
        for d in sides
    ]
    assert vm.BaselineComparison().run(*lazy).status == "fail"


def test_what_a_constant_scores_is_only_scores():
    df = frame(600)
    amounts = ds(df.assign(y=df["b"] + 5, p=df["b"] + 5.1), prediction="p", task="regression")
    metrics = vm.BaselineComparison().run(amounts, amounts).metrics
    assert metrics["constant.mape"] > 0
    assert not [k for k in metrics if k.startswith("constant.mape_")]


class Plus:
    """Off by so much, and without an answer for the row with x = ``gap``."""

    def __init__(self, by, gap=None):
        self.by, self.gap = by, gap

    def predict(self, X):
        said = X["x"].to_numpy(dtype=float) + self.by
        return said if self.gap is None else np.where(X["x"] == self.gap, np.nan, said)


def test_two_models_need_two_names():
    with pytest.raises(ValueError, match="1 and '1' read the same"):
        vm.ModelComparison({1: Plus(0), "1": Plus(2)})


def test_a_model_has_to_answer_for_all_rows_and_not_only_for_the_sample():
    df = pd.DataFrame({"x": range(30_000), "y": np.arange(30_000.0)})
    data = vm.Dataset(df, "y", task="regression")
    seen = {*df.sample(20_000, random_state=0)["x"]}
    outside = next(k for k in range(30_000) if k not in seen)
    models = {"hole": Plus(0, gap=outside), "always": Plus(0.001), "worse": Plus(1)}
    res = vm.ModelComparison(models, rounds=5).run(data)
    assert res.metrics["score.hole"] is None and "hole" in res.left_out
    assert res.summary.startswith("always beats worse")
    assert "Scored on 20,000 random rows of the 30,000 with a label." in res.summary
    assert (res.metrics["labelled_rows"], res.metrics["evaluated_rows"]) == (30_000, 20_000)
    few = vm.ModelComparison({"a": Plus(0), "b": Plus(1)}, rounds=5).run(data.rows(np.arange(200)))
    assert "random rows" not in few.summary


def rare(seed, rows=6000):
    """2% of the rows are positive, and a good model gives hardly any of them 50%."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(rng.normal(size=(rows, 3)), columns=list("abc"))
    z = -5 + 1.2 * d["a"] + d["b"] * d["c"]
    d["proba"] = 1 / (1 + np.exp(-z))
    d["y"] = (rng.random(rows) < d["proba"]).astype(int)
    return d.assign(p=(d["proba"] > 0.5).astype(int))


def test_a_good_model_of_a_rare_class_needs_another_threshold():
    """Its classes are no better than those of a simple model, and its probabilities are."""
    now, old = rare(1), rare(2)
    now["p"] = 0
    res = vm.BaselineComparison().run(*(ds(d, prediction="p", proba="proba") for d in (now, old)))
    assert res.metrics["certainty"] < 0.1 and res.status == "warn"
    assert res.metrics["order_certainty"] > 0.9 and "look for a better threshold" in res.summary
    now["proba"] = now["proba"].sample(frac=1, random_state=0).to_numpy()  # now it knows nothing
    res = vm.BaselineComparison().run(*(ds(d, prediction="p", proba="proba") for d in (now, old)))
    assert res.metrics["order_certainty"] < 0.1 and res.status == "fail"
    assert "threshold" not in res.summary
    bare = vm.BaselineComparison().run(
        *(ds(d.drop(columns="proba"), prediction="p") for d in (now, old))
    )
    assert bare.status == "fail" and "order_certainty" not in bare.metrics
