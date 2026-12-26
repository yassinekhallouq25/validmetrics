"""Against simple models, and models against each other."""

import numpy as np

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
