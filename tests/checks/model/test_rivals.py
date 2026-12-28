"""Against simple models, and models against each other."""

import numpy as np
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
    assert nearly.metrics["certainty"] < 0.2 and nearly.status == "fail"
    useless = judged(lambda d: d["y"].mode()[0] if not amount else 5.0)
    assert useless.metrics["certainty"] == 0 and useless.status == "fail"


def test_what_a_constant_scores_is_only_scores():
    df = frame(600)
    amounts = ds(df.assign(y=df["b"] + 5, p=df["b"] + 5.1), prediction="p", task="regression")
    metrics = vm.BaselineComparison().run(amounts, amounts).metrics
    assert metrics["constant.mape"] > 0
    assert not [k for k in metrics if k.startswith("constant.mape_")]
