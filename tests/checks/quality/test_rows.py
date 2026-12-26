"""Equal and unusual rows."""

import numpy as np
import pandas as pd

import validmetrics as vm
from samples import ds, frame, survey


def test_rows_that_are_equal_by_chance():
    """In a table with few different values, equal rows are no copies."""
    for check, metric in ((vm.DuplicateRows, "duplicate"), (vm.ConflictingLabels, "conflict")):
        res = check().run(ds(survey()))
        assert res.metrics[f"{metric}_share"] > 0.1 and res.status == "pass", check
        assert "(chance explains up to " in res.conditions[0].text
    df = frame(500)
    res = vm.DuplicateRows().run(ds(pd.concat([df, df.head(60)], ignore_index=True)))
    assert res.status == "fail" and res.metrics["chance.duplicate_share"] == 0
    assert res.conditions[0].text == "Warns above 1%"


def test_unusual_rows():
    rng = np.random.default_rng(0)

    def base(seed):
        values = np.random.default_rng(seed).normal(size=(1500, 4))
        return pd.DataFrame(values, columns=list("abcd"))

    quiet = vm.UnusualRows().run(vm.Dataset(base(1)))
    assert quiet.status == "pass" and quiet.summary.endswith("normal for data of this size.")
    odd = base(1)
    odd.iloc[:120] = rng.choice([-4.5, 4.5], (120, 4))
    res = vm.UnusualRows().run(vm.Dataset(odd))
    assert res.status == "warn" and res.rows[:120].mean() > 0.9 and res.rows[120:].mean() < 0.01
    skewed = np.random.default_rng(3).lognormal(0, 1, (1500, 2))  # many far values, none odd
    assert vm.UnusualRows().run(pd.DataFrame(skewed, columns=["a", "b"])).status == "pass"
